function generate_tracking_data(outputDir, count, mode)
% Generate independent continuous CDL-B trajectories.  No training is run.
%   generate_tracking_data('data',100,'main') creates four Doppler files.
%   generate_tracking_data('data',16,'delay') creates a dense 25-Hz file.
%   generate_tracking_data('data',1,'check') verifies the extraction method.
if nargin < 1, outputDir = fullfile(fileparts(mfilename('fullpath')), 'data'); end
if nargin < 2, count = 100; end
if nargin < 3, mode = 'main'; end
validateattributes(count, {'numeric'}, {'scalar','integer','positive'});
if ~exist(outputDir, 'dir'), mkdir(outputDir); end

if strcmp(mode, 'check')
    verifyExtraction();
    return;
end
if strcmp(mode, 'main')
    requested = (0:20)' * [1 5 15 30];
    sampleMs = unique(requested(:)).';
    dopplers = [5 25 50 100];
    seedBase = 820001;
elseif strcmp(mode, 'delay')
    sampleMs = 0:1300;
    dopplers = 25;
    seedBase = 920001;
else
    error('Unknown generation mode %s', mode);
end

for fd = dopplers
    if strcmp(mode,'main')
        filename = fullfile(outputDir, sprintf('trajectories_%dhz.mat',fd));
    else
        filename = fullfile(outputDir, 'delay_25hz.mat');
    end
    if isfile(filename)
        old = load(filename, 'time_ms','seeds','fd');
        assert(old.fd==fd && isequal(double(old.time_ms),sampleMs) && ...
            isequal(double(old.seeds), seedBase+(0:count-1)), 'Existing data does not match request: %s', filename);
        fprintf('Already generated %s\n',filename);
        continue;
    end
    seeds = int32(seedBase+(0:count-1));
    time_ms = int32(sampleMs);
    H = complex(zeros(16,64,numel(sampleMs),count,'single'));
    startTime = tic;
    for j = 1:count
        H(:,:,:,j) = extractTrajectory(fd, double(seeds(j)), sampleMs);
        if j == 1 || mod(j,10)==0 || j==count
            fprintf('CDL-B %g Hz: %d/%d trajectories (%.1f s)\n',fd,j,count,toc(startTime));
        end
    end
    assert(all(isfinite(H),'all') && all(sum(abs(H).^2,[1 2])>0,'all'), 'Invalid channel values.');
    % Explicitly record the physical and extraction settings. H is raw CDL-B.
    metadata = struct('profile','CDL-B','nt',64,'nr',16,'carrier_hz',40e9,...
        'delay_spread_seconds',30e-9,'antenna_spacing_wavelengths',0.5,...
        'reference_gain_density',200,'waveform_sample_rate_hz',15.36e6,...
        'nrb',25,'subcarrier_spacing_khz',15,'subcarrier_index',1,...
        'ofdm_symbol_index',1,'matlab_version',version,'raw_unscaled',true,...
        'sampling','CDL model evaluated continuously at the exact selected gain time; sparse OFDM linear extraction');
    partial = [filename '.partial.mat'];
    save(partial, 'H','time_ms','seeds','fd','metadata','-v7');
    movefile(partial,filename,'f');
    fprintf('Saved %s, shape %s\n',filename, mat2str(size(H)));
    clear H;
end
end

function cdl = makeChannel(fd, seed, density, initialTime, durationMs)
cdl = nrCDLChannel;
cdl.DelayProfile = 'CDL-B';
cdl.DelaySpread = 30e-9;
cdl.CarrierFrequency = 40e9;
cdl.MaximumDopplerShift = fd;
cdl.SampleRate = 15.36e6;
cdl.SampleDensity = density;
cdl.TransmitAntennaArray.Size = [64 1 1 1 1];
cdl.ReceiveAntennaArray.Size = [16 1 1 1 1];
cdl.TransmitAntennaArray.ElementSpacing = [.5 1 1 1];
cdl.ReceiveAntennaArray.ElementSpacing = [.5 1 1 1];
cdl.Seed = seed;
cdl.InitialTime = initialTime;
cdl.ChannelFiltering = false;
cdl.NumTimeSamples = round(durationMs*1e-3*cdl.SampleRate);
cdl.OutputDataType = 'single';
end

function [H,offset] = extractTrajectory(fd,seed,sampleMs)
% The existing generator fixes its timing offset on the first 10.5 ms,
% then calls nrPerfectChannelEstimate to retain subcarrier 1, OFDM symbol 1
% of each slot. Only that one OFDM coefficient is required here.
%
% A single gain sample per desired millisecond is sufficient: the first
% OFDM-symbol start selects the nearest gain snapshot in the original
% high-rate (density=200) time grid. The seed determines all paths/phases.
% Evaluate the same deterministic CDL realization over the entire requested
% duration, with a 1-kHz gain grid aligned to those selected snapshots.
reference = makeChannel(fd,seed,200,0,11);
[firstGains, firstTimes] = reference();
filters = getPathFilters(reference);
offset = nrPerfectTimingEstimate(firstGains(firstTimes<=.0105+1e-8,:,:,:), filters);
info = nrOFDMInfo(25,15);
symbolTime = (info.CyclicPrefixLengths(1)+offset)/info.SampleRate;
step = mean(diff(firstTimes));
assert(abs(1e-3/step-round(1e-3/step))<1e-6, 'Reference gains do not align to milliseconds.');
% Match the original zero-order-hold nearest-snapshot convention, including
% the timing offset. Half-grid ties use the later sample.
shift = floor(symbolTime/step+0.5)*step;
clear firstGains firstTimes reference;

density = 1000/(2*fd);
channel = makeChannel(fd,seed,density,shift,max(sampleMs)+2);
[allGains, allTimes] = channel();
assert(abs(allTimes(1)-shift)<1e-8,'Unexpected channel start time.');
indices = sampleMs+1;
assert(max(indices)<=numel(allTimes));
assert(max(abs(allTimes(indices(:))-shift-sampleMs(:)*1e-3))<1e-8, 'Channel gain times are misaligned.');

% Compute the exact linear OFDM response of each unit path for this
% timing offset using MATLAB itself. This avoids constructing a full
% 300-subcarrier grid for all antenna pairs and all requested time steps.
np = size(filters,2);
basis = complex(reshape(eye(np,'single'),[1 np np 1]));
basisGrid = nrPerfectChannelEstimate(basis,filters,25,15,0,offset,0);
weights = reshape(basisGrid(1,1,1,:),1,np);
gains = permute(allGains(indices,:,:,:),[2 4 3 1]);
H = reshape(weights*reshape(gains,np,[]),16,64,numel(sampleMs));
end

function verifyExtraction()
% Compare against the original full-grid procedure for short deterministic
% trajectories, with a seed not used in the reported experiments.
for fd = [5 25 50 100]
    for seed = [820001 820002]
        [actual, offset] = extractTrajectory(fd,seed,0:19);
        cdl = makeChannel(fd,seed,200,0,21);
        [gains,times] = cdl();
        filters = getPathFilters(cdl);
        expected = complex(zeros(16,64,20,'single'));
        for start = [0 10]
            inds = times>=start/1000-1e-8 & times<=(start+10.5)/1000+1e-8;
            grid = nrPerfectChannelEstimate(gains(inds,:,:,:), filters,25,15,0,offset,times(inds));
            expected(:,:,start+(1:10)) = permute(reshape(grid(1,1:14:140,:,:),10,16,64),[2 3 1]);
            clear grid;
        end
        err = norm(actual(:)-expected(:))/max(norm(expected(:)),eps);
        fprintf('Check fd=%g seed=%d, relative extraction error=%.3g\n',fd,seed,err);
        assert(err<3e-5, 'Sparse extraction is inconsistent with full-grid output.');
    end
end
end
