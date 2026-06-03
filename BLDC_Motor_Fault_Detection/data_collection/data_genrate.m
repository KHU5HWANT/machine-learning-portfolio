% Define model name
model_name = 'BLDC_final';
load_system(model_name);

% Block path (cleaned up spaces)
block_path = 'BLDC_final/C_Stator_step' ; 
fault_val = 3;
original_fault_time = get_param(block_path, 'Time');

% --- 1. Define Window Parameters ---
window_size = 100; 
stride = 20; % Stride equals window size (Non-overlapping windows)

% Pre-define column names for the CSV
column_names = {'Avg_Ia', 'RMS_Ia', 'P2P_Ia', 'THD_Ia', 'FFT_Ia', ...
                'Avg_Ib', 'RMS_Ib', 'P2P_Ib', 'THD_Ib', 'FFT_Ib', ...
                'Avg_Ic', 'RMS_Ic', 'P2P_Ic', 'THD_Ic', 'FFT_Ic', 'Fault_Label'};

for i = 1:40
    % Randomize fault time between 0.2s and 0.6s
    fault_time = 0.0625 + rand*0.125; 
    set_param(block_path, 'Time', num2str(fault_time));
    
    % Run simulation
    simOut = sim(model_name);
    
    currents = simOut.I_abc.Data;
    time_array = simOut.I_abc.Time;

    Ia = currents(:, 1); 
    Ib = currents(:, 2); 
    Ic = currents(:, 3);
    
    num_total_samples = length(Ia);
    
    % Calculate the total number of non-overlapping windows
    num_windows = floor((num_total_samples - window_size) / stride) + 1;
    
    % Pre-allocate the dataset array 
    dataset = zeros(num_windows, 16); 
    
    % --- 2. Loop Through Each Window ---
    for w = 1:num_windows
        
        start_idx = (w-1)*stride + 1;
        end_idx = start_idx + window_size - 1;
        
        win_Ia = Ia(start_idx:end_idx);
        win_Ib = Ib(start_idx:end_idx);
        win_Ic = Ic(start_idx:end_idx);
        
        % Use the time at the END of the window to determine if the fault has occurred
        win_time = time_array(end_idx); 
        
        % --- 3. Calculate Features ---
        % Phase A 
        avg_Ia = mean(win_Ia); rms_Ia = rms(win_Ia); p2p_Ia = max(win_Ia) - min(win_Ia); thd_Ia = manual_thd(win_Ia);
        fft_vals_Ia = abs(fft(win_Ia)); max_fft_Ia = max(fft_vals_Ia(2:floor(end/2))); 
        % Phase B 
        avg_Ib = mean(win_Ib); rms_Ib = rms(win_Ib); p2p_Ib = max(win_Ib) - min(win_Ib); thd_Ib = manual_thd(win_Ib);
        fft_vals_Ib = abs(fft(win_Ib)); max_fft_Ib = max(fft_vals_Ib(2:floor(end/2)));
        % Phase C 
        avg_Ic = mean(win_Ic); rms_Ic = rms(win_Ic); p2p_Ic = max(win_Ic) - min(win_Ic); thd_Ic = manual_thd(win_Ic);
        fft_vals_Ic = abs(fft(win_Ic)); max_fft_Ic = max(fft_vals_Ic(2:floor(end/2)));
        
        % --- 4. Determine the Label ---
        if win_time >= fault_time
            label = fault_val; % Fault active
        else
            label = 0; % Healthy
        end
        
        % --- 5. Store in the Dataset Array ---
        dataset(w, :) = [avg_Ia, rms_Ia, p2p_Ia, thd_Ia, max_fft_Ia, ...
                         avg_Ib, rms_Ib, p2p_Ib, thd_Ib, max_fft_Ib, ...
                         avg_Ic, rms_Ic, p2p_Ic, thd_Ic, max_fft_Ic, label];
    end
    
    % --- 6. Export to CSV ---
    dataTable = array2table(dataset, 'VariableNames', column_names);
    
   
        writetable(dataTable, 'motor_fault_dataset_non_overlapping.csv', 'WriteMode', 'append');
    
    disp(['Iteration ', num2str(i), ': Extracted ', num2str(num_windows), ' non-overlapping windows.']);
end

% Restore block parameter after loop
set_param(block_path, 'Time', original_fault_time);
disp('Simulation loops complete. Model restored to original state.');

% --- Custom Helper Function for THD ---
function thd_val = manual_thd(signal)
    if isempty(signal)
        thd_val = 0;
        return;
    end
    
    sig_ac = signal - mean(signal);
    L = length(sig_ac);
    
    Y = abs(fft(sig_ac)) / L;
    Y = Y(1:floor(L/2)+1);
    
    if length(Y) > 2
        Y(2:end-1) = 2 * Y(2:end-1);
        fund_rms = max(Y) / sqrt(2);
        total_ac_rms = rms(sig_ac);
        thd_val = sqrt(max(0, total_ac_rms^2 - fund_rms^2)) / fund_rms;
    else
        thd_val = 0; 
    end
end