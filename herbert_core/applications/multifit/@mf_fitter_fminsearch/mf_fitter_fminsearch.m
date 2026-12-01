classdef mf_fitter_fminsearch < mf_fitter_base
% Nelder-Mead simplex derivative-free optimizer using MATLAB fminsearch
%
% Suitable for noisy or non-smooth objective landscapes (such as Monte Carlo
% resolution convolution with small mc_points) where finite-difference
% Jacobians in Levenberg-Marquardt may struggle. Supports optional parameter
% fitting ranges (bounds) without requiring any additional MATLAB toolboxes.

    properties (Constant)
        name = 'fminsearch'
    end

    properties (Constant, Access = protected)
        default_fit_control_parameters_ = [200, 200, 1e-4, 1e-4]
    end

    properties (Access = protected)
        fit_control_parameters_ = mf_fitter_fminsearch.default_fit_control_parameters_
    end

    properties (Dependent)
        fit_control_parameters  % Control parameters [max_iter, max_fun_evals, tol_x, tol_fun]
    end

    methods
        function obj = mf_fitter_fminsearch()
            % Construct Nelder-Mead simplex fitter.
        end

        function val = get.fit_control_parameters(obj)
            val = obj.fit_control_parameters_;
        end

        function obj = set.fit_control_parameters(obj, val)
            err_id = 'HERBERT:mf_fitter_fminsearch:invalid_argument';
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
            val = mf_fitter_fminsearch.default_fit_control_parameters_;
        end

        function tf = supports_bounds_(~)
            tf = true;
        end

        function [p_best, sig, cor, chisqr_red, converged] = minimize_( ...
                obj, eval_fn, yval, wt, pfin, ~, options)
            npfree = numel(pfin);
            nnorm = max(numel(yval) - npfree, 1);

            if npfree == 0
                f0 = eval_fn(pfin, false);
                r0 = wt .* (yval - f0);
                p_best = pfin(:);
                sig = zeros(0, 1);
                cor = zeros(0, 0);
                chisqr_red = (r0' * r0) / nnorm;
                converged = true;
                return
            end

            [lb, ub] = obj.resolve_bounds_(npfree);
            has_bounds = any(isfinite(lb)) || any(isfinite(ub));
            p0 = pfin(:);
            if has_bounds
                out_of_bounds = (p0 < lb) | (p0 > ub);
                if any(out_of_bounds)
                    warning('HERBERT:mf_fitter_fminsearch:initial_out_of_bounds', ...
                        'Initial parameter(s) clamped to supplied fitting ranges');
                    p0 = min(max(p0, lb), ub);
                end
            end

            ctrl = obj.parse_control_options_(options);
            fcp = ctrl.fcp;
            max_iter = fcp(1);
            if max_iter == obj.default_fit_control_parameters_(1)
                max_iter = max(200 * npfree, max_iter);
            end
            if isfield(ctrl.extra, 'MaxIter')
                max_iter = ctrl.extra.MaxIter;
            elseif isfield(ctrl.extra, 'MaxIterations')
                max_iter = ctrl.extra.MaxIterations;
            end
            max_evals = fcp(2);
            if max_evals == obj.default_fit_control_parameters_(2)
                max_evals = max(200 * npfree, max_iter * 2);
            end
            if isfield(ctrl.extra, 'MaxFunEvals')
                max_evals = ctrl.extra.MaxFunEvals;
            elseif isfield(ctrl.extra, 'MaxFunctionEvaluations')
                max_evals = ctrl.extra.MaxFunctionEvaluations;
            end
            tol_x = fcp(3);
            if isfield(ctrl.extra, 'TolX')
                tol_x = ctrl.extra.TolX;
            end
            tol_fun = fcp(4);
            if isfield(ctrl.extra, 'TolFun')
                tol_fun = ctrl.extra.TolFun;
            end

            if ctrl.listing > 0
                disp_mode = 'iter';
                disp('----------------------------------------------------')
                fprintf(['Beginning fminsearch fit (Nelder-Mead simplex) with: \n' ...
                    'max %d iterations; max %d func eval;\n' ...
                    'tol_x %g;  TolFun %g\n'], ...
                    max_iter,max_evals,tol_x,tol_fun);
                disp('----------------------------------------------------')
            else
                disp_mode = 'off';
            end

            opts = optimset('Display', disp_mode, ...
                'MaxIter', max_iter, ...
                'MaxFunEvals', max_evals, ...
                'TolX', tol_x, ...
                'TolFun', tol_fun);

            function chi2 = obj_fun(p)
                if has_bounds && any(p(:) < lb | p(:) > ub)
                    chi2 = inf;
                    return
                end
                f = eval_fn(p(:), false);
                r = wt .* (yval - f);
                chi2 = r' * r;
            end

            [p_best, fval, exitflag] = fminsearch(@obj_fun, p0, opts);
            p_best = p_best(:);
            chisqr_red = fval / nnorm;
            converged = (exitflag == 1);
            if ~converged
                warning('HERBERT:mf_fitter_fminsearch:not_converged', ...
                    'WARNING: fminsearch did not converge within iteration/evaluation limit');
            end

            dp = 1e-4;
            if isfield(ctrl.extra, 'FinDiffRelStep')
                dp = ctrl.extra.FinDiffRelStep;
            end
            [sig, cor] = obj.estimate_covariance_(eval_fn, wt, p_best, chisqr_red, struct('dp', dp));
        end
    end
end
