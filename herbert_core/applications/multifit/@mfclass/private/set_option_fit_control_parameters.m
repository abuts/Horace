function [val, ok, mess, obj] = set_option_fit_control_parameters (obj, val_in)
% Set fit control parameters on the currently selected mf_fitter
%
% Standard format function: must allow the following:
%
% Fill default:
%   >> [val, ok, mess, obj] = set_option_fit_control_parameters (obj)
%
% Set value, checking if ok and parsing if necessary; mess='' if OK, error message if not
%   >> [val, ok, mess, obj] = set_option_fit_control_parameters (obj, val_in)


% Original author: T.G.Perring
%


ok = true;
mess = '';
fitter = obj.resolve_fitter_();

if nargin < 2
    % Default for the selected fitter
    fitter = fitter.reset_fit_control_parameters();
    val = fitter.fit_control_parameters;
    obj.fitter_ = fitter;
else
    % Delegate validation and storage to the selected fitter
    try
        fitter.fit_control_parameters = val_in;
        val = fitter.fit_control_parameters;
        obj.fitter_ = fitter;
    catch ME
        if endsWith(ME.identifier, ':invalid_argument')
            [val, ok, mess] = set_option_error_return(ME.message);
        else
            rethrow(ME);
        end
    end
end

