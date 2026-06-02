import socket
import struct
import threading
import numpy as np
import pandas as pd
import joblib
from collections import deque

import dash
from dash import dcc, html
from dash.dependencies import Input, Output
import plotly.graph_objs as go


FEATURE_COLUMNS = ['Avg_Ia', 'RMS_Ia', 'P2P_Ia', 'THD_Ia', 'FFT_Ia',
                   'Avg_Ib', 'RMS_Ib', 'P2P_Ib', 'THD_Ib', 'FFT_Ib',
                   'Avg_Ic', 'RMS_Ic', 'P2P_Ic', 'THD_Ic', 'FFT_Ic']
UDP_IP = "127.0.0.1"
UDP_PORT = 5005
WINDOW_SIZE = 100
STRIDE_STEP = 20
FAULT_MAP = {
    0: {"label": "HEALTHY", "color": "green"},
    1: {"label": "OPEN CIRCUIT FAULT", "color": "red"},
    2: {"label": "STATOR UNBALANCED FAULT", "color": "orange"},
    3: {"label": "UNBALANCED ROTOR LOAD FAULT", "color": "purple"},
}

try:
    ml_model = joblib.load('XGb_Motor.joblib') 
    print("Successfully loaded ML model.")
except:
    print("WARNING: Could not load 'my_trained_model.pkl'. Using a dummy model for testing.")
    ml_model = None


PLOT_POINTS = 50
live_data = {
    'time': deque(maxlen=PLOT_POINTS),
    'rms_a': deque(maxlen=PLOT_POINTS), 'rms_b': deque(maxlen=PLOT_POINTS), 'rms_c': deque(maxlen=PLOT_POINTS),
    'fft_a': deque(maxlen=PLOT_POINTS), 'fft_b': deque(maxlen=PLOT_POINTS), 'fft_c': deque(maxlen=PLOT_POINTS),
    'status': 'WAITING FOR DATA...',
    'status_color': 'gray',
    'window_count': 0
}


def manual_thd(signal):
    if len(signal) == 0: return 0.0
    sig_ac = signal - np.mean(signal)
    L = len(sig_ac)
    Y = np.abs(np.fft.fft(sig_ac)) / L
    Y = Y[:L//2 + 1] 
    if len(Y) > 2:
        Y[1:-1] = 2 * Y[1:-1] 
        fund_rms = np.max(Y) / np.sqrt(2)
        total_ac_rms = np.sqrt(np.mean(sig_ac**2))
        return np.sqrt(max(0, total_ac_rms**2 - fund_rms**2)) / fund_rms
    return 0.0

def calculate_features(win_data):
    avg_val = np.mean(win_data)
    rms_val = np.sqrt(np.mean(win_data**2))
    p2p_val = np.max(win_data) - np.min(win_data)
    thd_val = manual_thd(win_data)
    fft_vals = np.abs(np.fft.fft(win_data))
    half_L = len(win_data) // 2
    max_fft = np.max(fft_vals[1:half_L]) if half_L > 1 else 0 
    return avg_val, rms_val, p2p_val, thd_val, max_fft


def udp_listener_thread():
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind((UDP_IP, UDP_PORT))
    
    buffer_Ia, buffer_Ib, buffer_Ic = [], [], []
    
    while True:
        data, addr = sock.recvfrom(24) 
        i_a, i_b, i_c = struct.unpack('<ddd', data)
        
        buffer_Ia.append(i_a)
        buffer_Ib.append(i_b)
        buffer_Ic.append(i_c)
        
        if len(buffer_Ia) >= WINDOW_SIZE:
            win_Ia = np.array(buffer_Ia)
            win_Ib = np.array(buffer_Ib)
            win_Ic = np.array(buffer_Ic)
            
        
            fA = calculate_features(win_Ia)
            fB = calculate_features(win_Ib)
            fC = calculate_features(win_Ic)
            
           
            feature_row = [
                fA[0], fA[1], fA[2], fA[3], fA[4],
                fB[0], fB[1], fB[2], fB[3], fB[4],
                fC[0], fC[1], fC[2], fC[3], fC[4]
            ]
            
            
            if ml_model is not None:
               
                feature_df = pd.DataFrame([feature_row], columns=FEATURE_COLUMNS)
                prediction = int(ml_model.predict(feature_df)[0])
            else:
               
                prediction = 1 if fA[1] > 10 else 0
            if ml_model is not None:
                    
                    feature_df = pd.DataFrame([feature_row], columns=FEATURE_COLUMNS)
                    print("\n--- Live Feature Values ---")
                    print(feature_df.to_string())
                    prediction = int(ml_model.predict(feature_df)[0])
                    print(f"Prediction: {prediction} -> {FAULT_MAP.get(prediction)}")        
            
            live_data['window_count'] += 1
            live_data['time'].append(live_data['window_count'])
            
            live_data['rms_a'].append(fA[1]); live_data['rms_b'].append(fB[1]); live_data['rms_c'].append(fC[1])
            live_data['fft_a'].append(fA[4]); live_data['fft_b'].append(fB[4]); live_data['fft_c'].append(fC[4])
            
            if prediction == 1:
                live_data['status'] = "OPEN CIRCUIT FAULT"
                live_data['status_color'] = "red"
            elif prediction == 2:
                live_data['status'] = "STATOR UNBALANCED FAULT"
                live_data['status_color'] = "orange"
            elif prediction == 3:
                live_data['status'] = "UNBALANCED ROTOR LOAD FAULT"
                live_data['status_color'] = "purple"
            else:
                live_data['status'] = "HEALTHY"
                live_data['status_color'] = "green"
            
            # Slide buffers
            buffer_Ia = buffer_Ia[STRIDE_STEP:]
            buffer_Ib = buffer_Ib[STRIDE_STEP:]
            buffer_Ic = buffer_Ic[STRIDE_STEP:]


threading.Thread(target=udp_listener_thread, daemon=True).start()


app = dash.Dash(__name__)

app.layout = html.Div(style={'font-family': 'Arial'}, children=[
    html.H1("Live Motor Fault Detection Dashboard", style={'textAlign': 'center'}),
    
   
    html.Div(id='live-status', style={
        'fontSize': '40px', 'fontWeight': 'bold', 'textAlign': 'center', 
        'padding': '20px', 'margin': '20px', 'border': '2px solid black', 'borderRadius': '10px'
    }),
    
    
    dcc.Graph(id='live-rms-graph'),
    
   
    dcc.Graph(id='live-fft-graph'),
    
    
    dcc.Interval(id='graph-update', interval=500, n_intervals=0)
])

@app.callback(
    [Output('live-status', 'children'),
     Output('live-status', 'style'),
     Output('live-rms-graph', 'figure'),
     Output('live-fft-graph', 'figure')],
    [Input('graph-update', 'n_intervals')]
)
def update_dashboard(n):
    
    status_text = live_data['status']
    status_style = {
        'fontSize': '40px', 'fontWeight': 'bold', 'textAlign': 'center', 
        'padding': '20px', 'margin': '20px', 'border': f'4px solid {live_data["status_color"]}', 
        'borderRadius': '10px', 'color': 'white', 'backgroundColor': live_data['status_color']
    }
    
    x_time = list(live_data['time'])
    
    rms_fig = go.Figure()
    rms_fig.add_trace(go.Scatter(x=x_time, y=list(live_data['rms_a']), mode='lines+markers', name='Phase A RMS'))
    rms_fig.add_trace(go.Scatter(x=x_time, y=list(live_data['rms_b']), mode='lines+markers', name='Phase B RMS'))
    rms_fig.add_trace(go.Scatter(x=x_time, y=list(live_data['rms_c']), mode='lines+markers', name='Phase C RMS'))
    rms_fig.update_layout(title='Live RMS Currents', xaxis_title='Window #', yaxis_title='RMS Value (A)', template='plotly_dark')
    
    # 3. Build FFT Figure
    fft_fig = go.Figure()
    fft_fig.add_trace(go.Scatter(x=x_time, y=list(live_data['fft_a']), mode='lines+markers', name='Phase A FFT Max'))
    fft_fig.add_trace(go.Scatter(x=x_time, y=list(live_data['fft_b']), mode='lines+markers', name='Phase B FFT Max'))
    fft_fig.add_trace(go.Scatter(x=x_time, y=list(live_data['fft_c']), mode='lines+markers', name='Phase C FFT Max'))
    fft_fig.update_layout(title='Live Peak FFT Amplitudes', xaxis_title='Window #', yaxis_title='Amplitude', template='plotly_dark')
    
    return status_text, status_style, rms_fig, fft_fig
if __name__ == '__main__':
    print("Starting Web Dashboard... Open http://127.0.0.1:8050/ in your browser.")
    # debug=False is required when threading with UDP sockets to prevent the port binding twice
    app.run(debug=False, port=8050)












