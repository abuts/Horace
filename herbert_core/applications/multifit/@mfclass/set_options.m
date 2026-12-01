function obj = set_options (obj, varargin)
% Set options:
%
%   >> obj = obj.set_options ('-default')       % set default values for all options
%   >> obj = obj.set_options (name, value)      % set the named option
%   >> obj = obj.set_options (name, '-default') % set the named option to default
%   >> obj = obj.set_options (name1, value1, name2, value2,...)
%                                               % set the named options ('-default'
%                                               % is a valid value for any name)
%
% Available options are:
%
%   fit_control_parameters  Vector of control parameters for the active fitter
%               (see obj.fitter.fit_control_parameters for the active fitter):
%               - 'lsqr' (default): [dp, max_iter, tol]  [Default: [1e-4, 20, 1e-3]]
%                   dp          Relative change in parameter value for numerical
%                              derivative (|dp| >= 1e-12):
%                               - dp > 0: forward difference (f(p+h)-f(p))/h
%                               - dp < 0: central difference (f(p+h)-f(p-h))/(2h)
%                   max_iter    Maximum number of iterations (integer >= 0)
%                   tol         Chi-squared convergence criterion:
%                               > 0 relative change; < 0 absolute change
%               - 'fminsearch': [max_iter, max_fun_evals, tol_x, tol_fun]
%                               [Default: [600, 1200, 1e-6, 1e-6]]
%               - 'lsqnonlin':  [fd_step, max_iter, tol_fun, tol_step]
%                               [Default: [1e-4, 400, 1e-6, 1e-6]]
%               - 'particleswarm': [swarm_size, max_iter, max_stall_iter, tol_fun]
%                               [Default: [30, 200, 20, 1e-6]]
%
%   listing     Verbosity of output listing to screen:
%                =0 for no printing to command window 
%                =1 prints iteration summary to command window 
%                =2 additionally prints parameter values at each iteration 
%                =3 additionally lists which datasets were computed for the
%                   foreground and background functions. Diagnostic tool.
%
%   selected    If true, then return the calculated data values
%              for a simulation or the result of a fit only at unmasked
%              data points and that would be retained for fitting (i.e. 
%              exclude points with zero errors)
%               If false, calculate at all data points
%              [Default: true]
%
%   squeeze_xye If the selected option is set to true, then in the case of
%              x-y-e data only (i.e. non-object data only) return the
%              calculated data values:
%               If true: delete all data points that are masked or removed
%              from fitting
%               If false: set the value of such data poiints to NaN and the
%              errors to 0
%              [Default: false]


% Original author: T.G.Perring


%--------------------------------------------------------------------------
% Add options and their set functions here
opt_names ={...
    'fit_control_parameters',...
    'listing',...
    'selected',...
    'squeeze_xye'};

opt_funcs = {...
    @set_option_fit_control_parameters,...
    @set_option_listing,...
    @set_option_selected,...
    @set_option_squeeze_xye};

%--------------------------------------------------------------------------
if numel(varargin)==0
    % Do nothing
    return
    
elseif numel(varargin)==1
    % Only one argument: only acceptable case is '-default'
    val_in = varargin{1};
    if ~isempty(val_in) && is_string(val_in) && strncmpi(val_in,'-default',max([2,numel(val_in)]))
        for i=1:numel(opt_names)
            if strcmp(opt_names{i}, 'fit_control_parameters')
                [options.(opt_names{i}), ~, ~, obj] = opt_funcs{i}(obj);
            else
                options.(opt_names{i}) = opt_funcs{i}();
            end
        end
        obj.options_ = options;
    else
        error('Unrecognised input argument')
    end
    
elseif rem(numel(varargin),2)==0
    % Name-value pairs
    for k=1:numel(varargin)/2
        opt_name = varargin{2*k-1};
        if ~isempty(opt_name) && is_string(opt_name)
            % currently 3 is the minimal number of letters which defines
            % unique option
            tf = strncmpi (opt_name, opt_names, 3);
            if sum(tf)==1
                i = find(tf);
                val_in = varargin{2*k};
                if ~isempty(val_in) && is_string(val_in) && strncmpi(val_in,'-default',max([2,numel(val_in)]))
                    if strcmp(opt_names{i}, 'fit_control_parameters')
                        [obj.options_.(opt_names{i}), ~, ~, obj] = opt_funcs{i}(obj);
                    else
                        obj.options_.(opt_names{i}) = opt_funcs{i}();
                    end
                else
                    if strcmp(opt_names{i}, 'fit_control_parameters')
                        [val,ok,mess,obj] = opt_funcs{i}(obj, val_in);
                    else
                        [val,ok,mess] = opt_funcs{i}(val_in);
                    end
                    if ok
                        obj.options_.(opt_names{i}) = val;
                    else
                        error_message(mess)
                    end
                end
            else
                error('HORACE:mf_class:invalid_argument', ...
                    'Unrecognised or ambiguous option name %s',opt_name)
            end
        else
            error('Must give option name as first argument')
        end
    end
    
else
    error('Check number and type of input arguments')
end

