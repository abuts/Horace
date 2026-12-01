classdef mock_mf_fitter < mf_fitter_base
% Test fitter subclass using MATLAB fminsearch via mf_fitter_base.minimize_
%
% Verifies that custom mf_fitter_base subclasses can replace mf_fitter_lsqr
% on both mfclass and mfclass_tobyfit using only minimize_().

    properties (Constant)
        name = 'mock_fminsearch'
    end

    properties (Constant, Access = protected)
        default_fit_control_parameters_ = [600, 1200, 1e-6, 1e-6]
    end

    properties (Access = protected)
        fit_control_parameters_ = mock_mf_fitter.default_fit_control_parameters_
    end

    properties (Dependent)
        fit_control_parameters
    end

    methods
        function obj = mock_mf_fitter()
        end

        function val = get.fit_control_parameters(obj)
            val = obj.fit_control_parameters_;
        end

        function obj = set.fit_control_parameters(obj, val)
            err_id = 'HERBERT:mock_mf_fitter:invalid_argument';
            val = obj.validate_fcp_vector_( ...
                val, err_id, 4, '[max_iter, max_fun_evals, tol_x, tol_fun]');
            if val(1) < 0 || rem(val(1), 1) ~= 0
                error(err_id, 'Maximum number of iterations must be an integer >= 0');
            end
            if val(2) < 0 || rem(val(2), 1) ~= 0
                error(err_id, 'Maximum number of function evaluations must be an integer >= 0');
            end
            if val(3) < 0
                error(err_id, 'Parameter tolerance TolX must be >= 0');
            end
            if val(4) < 0
                error(err_id, 'Function tolerance TolFun must be >= 0');
            end
            obj.fit_control_parameters_ = val;
        end
    end

    methods (Access = protected)
        function val = get_default_fit_control_parameters_(~)
            val = mock_mf_fitter.default_fit_control_parameters_;
        end

        function [p_best, sig, cor, chisqr_red, converged] = minimize_( ...
                obj, eval_fn, yval, wt, pfin, ~, options)
            npfree = numel(pfin);
            nnorm = max(numel(yval) - npfree, 1);

            if npfree == 0
                f0 = eval_fn(pfin, false);
                r0 = wt .* (yval - f0);
                p_best = pfin;
                sig = zeros(1, 0);
                cor = zeros(0, 0);
                chisqr_red = (r0' * r0) / nnorm;
                converged = true;
                return
            end

            function chi2 = obj_fun(p)
                f = eval_fn(p, false);
                r = wt .* (yval - f);
                chi2 = r' * r;
            end

            ctrl = obj.parse_control_options_(options);
            fcp = ctrl.fcp;
            opts = optimset('Display', 'off', ...
                'MaxIter', fcp(1), ...
                'MaxFunEvals', fcp(2), ...
                'TolX', fcp(3), ...
                'TolFun', fcp(4));
            [p_best, fval, exitflag] = fminsearch(@obj_fun, pfin, opts);
            chisqr_red = fval / nnorm;
            converged = (exitflag == 1);
            sig = zeros(size(p_best));
            cor = eye(npfree);
        end
    end
end
