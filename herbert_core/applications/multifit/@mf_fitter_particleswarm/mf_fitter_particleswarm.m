classdef mf_fitter_particleswarm < mf_fitter_base
% Global derivative-free particle swarm optimizer backed by Global Optimization
% Toolbox `particleswarm`.
%
% This optimizer requires finite parameter fitting ranges (lower and upper
% bounds) specified via set_fitting_ranges(lb, ub) or
% set_fitter_parameters('bounds', ...) on the fitting object.

    properties (Constant)
        name = 'particleswarm'
    end

    properties (Constant, Access = protected)
        default_fit_control_parameters_ = [30, 200, 20, 1e-4]
    end

    properties (Access = protected)
        fit_control_parameters_ = mf_fitter_particleswarm.default_fit_control_parameters_
    end

    properties (Dependent)
        fit_control_parameters  % Control parameters [swarm_size, max_iter, max_stall_iter, tol_fun]
    end

    methods
        function obj = mf_fitter_particleswarm()
            % Construct Particle Swarm global fitter.
        end

        function val = get.fit_control_parameters(obj)
            val = obj.fit_control_parameters_;
        end

        function obj = set.fit_control_parameters(obj, val)
            err_id = 'HERBERT:mf_fitter_particleswarm:invalid_argument';
            val = obj.validate_fcp_vector_( ...
                val, err_id, 4, '[swarm_size, max_iter, max_stall_iter, tol_fun]');
            if val(1) < 2 || rem(val(1), 1) ~= 0
                error(err_id, 'SwarmSize must be an integer >= 2');
            end
            if val(2) < 0 || rem(val(2), 1) ~= 0
                error(err_id, 'Maximum number of iterations must be an integer >= 0');
            end
            if val(3) < 0 || rem(val(3), 1) ~= 0
                error(err_id, 'Maximum stall iterations must be an integer >= 0');
            end
            if val(4) < 0
                error(err_id, 'Function tolerance must be >= 0');
            end
            obj.fit_control_parameters_ = val;
        end
    end

    methods (Static)
        function tf = is_available()
            % Return true when Global Optimization Toolbox `particleswarm` is available.
            tf = ~isempty(which('particleswarm'));
        end
    end

    methods (Access = protected)
        function val = get_default_fit_control_parameters_(~)
            val = mf_fitter_particleswarm.default_fit_control_parameters_;
        end

        function tf = supports_bounds_(~)
            tf = true;
        end

        function tf = requires_bounds_(~)
            tf = true;
        end

        function [p_best, sig, cor, chisqr_red, converged] = minimize_( ...
                obj, eval_fn, yval, wt, pfin, ~, options)
            if ~obj.is_available()
                error('HERBERT:mf_fitter_particleswarm:not_available', ...
                    'Fitter ''particleswarm'' requires Global Optimization Toolbox (particleswarm not found)');
            end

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
            ctrl = obj.parse_control_options_(options);
            fcp = ctrl.fcp;

            swarm_size = fcp(1);
            if swarm_size == obj.default_fit_control_parameters_(1)
                swarm_size = min(100, max(10 * npfree, 20));
            end
            if isfield(ctrl.extra, 'SwarmSize')
                swarm_size = ctrl.extra.SwarmSize;
            end
            max_iter = fcp(2);
            if isfield(ctrl.extra, 'MaxIterations')
                max_iter = ctrl.extra.MaxIterations;
            elseif isfield(ctrl.extra, 'MaxIter')
                max_iter = ctrl.extra.MaxIter;
            end
            max_stall = fcp(3);
            if isfield(ctrl.extra, 'MaxStallIterations')
                max_stall = ctrl.extra.MaxStallIterations;
            end
            tol_fun = fcp(4);
            if isfield(ctrl.extra, 'FunctionTolerance')
                tol_fun = ctrl.extra.FunctionTolerance;
            end

            if ctrl.listing > 0
                disp_mode = 'iter';
                disp('--------------------------------------------------------------------')
                fprintf(['Beginning particleswarm fit (Global derivative-free particle swarm\n'...
                    'optimizer backed by Global Optimization Toolbox particleswarm`) with: \n' ...
                    '%d swarm_size; %d max iterations;  TolFun %g\n'], ...
                    swarm_size,max_iter,tol_fun);
                disp('--------------------------------------------------------------------')
                
            else
                disp_mode = 'off';
            end

            opts = optimoptions('particleswarm', ...
                'Display', disp_mode, ...
                'SwarmSize', swarm_size, ...
                'MaxIterations', max_iter, ...
                'MaxStallIterations', max_stall, ...
                'FunctionTolerance', tol_fun);

            % Seed initial parameter guess inside the swarm if it lies within bounds
            p0 = pfin(:)';
            if all(p0 >= lb' & p0 <= ub') && ~isfield(ctrl.extra, 'InitialSwarmMatrix')
                opts.InitialSwarmMatrix = p0;
            elseif isfield(ctrl.extra, 'InitialSwarmMatrix')
                opts.InitialSwarmMatrix = ctrl.extra.InitialSwarmMatrix;
            end

            if isfield(ctrl.extra, 'HybridFcn')
                opts.HybridFcn = ctrl.extra.HybridFcn;
            end
            if isfield(ctrl.extra, 'UseParallel')
                opts.UseParallel = ctrl.extra.UseParallel;
            end

            function chi2 = obj_fun(p_row)
                f = eval_fn(p_row(:), false);
                r = wt .* (yval - f);
                chi2 = r' * r;
            end

            [p_best_row, fval, exitflag] = particleswarm(@obj_fun, npfree, lb(:)', ub(:)', opts);
            p_best = p_best_row(:);
            chisqr_red = fval / nnorm;
            converged = (exitflag > 0);
            if ~converged
                warning('HERBERT:mf_fitter_particleswarm:not_converged', ...
                    'WARNING: particleswarm did not converge (exitflag = %d)', exitflag);
            end

            dp = 1e-4;
            if isfield(ctrl.extra, 'FinDiffRelStep')
                dp = ctrl.extra.FinDiffRelStep;
            end
            [sig, cor] = obj.estimate_covariance_(eval_fn, wt, p_best, chisqr_red, struct('dp', dp));
        end
    end
end
