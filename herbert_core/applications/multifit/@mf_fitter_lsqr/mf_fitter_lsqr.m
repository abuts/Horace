classdef mf_fitter_lsqr < mf_fitter_base
% Default Levenberg-Marquardt least-squares fitter for mfclass / Tobyfit
%
% Wraps Herbert's serial and parallel Levenberg-Marquardt solvers
% (multifit_lsqr_ser and multifit_lsqr_par), preserving finite-difference
% Jacobian calculation, RNG state caching, and parallel execution via
% hpc_config.

    properties (Constant)
        name = 'lsqr'
    end

    properties (Constant, Access = protected)
        default_fit_control_parameters_ = [1e-4, 20, 1e-3]
    end

    properties (Access = protected)
        fit_control_parameters_ = mf_fitter_lsqr.default_fit_control_parameters_
    end

    properties (Dependent)
        fit_control_parameters  % Control parameters [rel_step, max_iter, tol_chisqr]
    end

    methods
        function obj = mf_fitter_lsqr()
            % Construct default Levenberg-Marquardt least-squares fitter.
        end

        function val = get.fit_control_parameters(obj)
            val = obj.fit_control_parameters_;
        end

        function obj = set.fit_control_parameters(obj, val)
            err_id = 'HERBERT:mf_fitter_lsqr:invalid_argument';
            val = obj.validate_fcp_vector_(val, err_id, 3, '[rel_step, max_iter, tol_chisqr]');
            if abs(val(1)) < 1e-12
                error(err_id, 'Relative step length magnitude must be >= 1e-12');
            end
            if val(2) < 0 || rem(val(2), 1) ~= 0
                error(err_id, 'Maximum number of iterations must be an integer >= 0');
            end
            obj.fit_control_parameters_ = val;
        end

        function [p_best, sig, cor, chisqr_red, converged] = fit(obj, w, xye, ...
                func, bfunc, pin, bpin, f_pass_caller_info, bf_pass_caller_info, ...
                pfin, p_info, options, perform_fit)
            % Run Levenberg-Marquardt least-squares minimization or chi2 evaluation.
            if nargin < 12 || ~isstruct(options)
                listing = 0;
                fcp = obj.fit_control_parameters;
            else
                if isfield(options, 'listing') && ~isempty(options.listing)
                    listing = options.listing;
                else
                    listing = 0;
                end
                if isfield(options, 'fit_control_parameters') && ~isempty(options.fit_control_parameters)
                    obj.fit_control_parameters = options.fit_control_parameters;
                end
                fcp = obj.fit_control_parameters;
            end
            if nargin < 13 || isempty(perform_fit)
                perform_fit = true;
            end

            if perform_fit && ~isempty(obj.bounds_)
                % Triggers clear bounds_not_supported warning for finite bounds
                obj.resolve_bounds_(numel(pfin));
            end

            [p_best, sig, cor, chisqr_red, converged] = multifit_lsqr( ...
                w, xye, func, bfunc, pin, bpin, ...
                f_pass_caller_info, bf_pass_caller_info, ...
                pfin, p_info, listing, fcp, perform_fit);
        end
    end

    methods (Access = protected)
        function val = get_default_fit_control_parameters_(~)
            val = mf_fitter_lsqr.default_fit_control_parameters_;
        end
    end
end
