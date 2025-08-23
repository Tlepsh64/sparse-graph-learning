import torch

from lib.nn.metrics import MaskedScoreFuctionLoss
from tsl.engines import Predictor


class LatentGraphPredictor(Predictor):
    def __init__(self,
                 graph_module_class,
                 graph_module_kwargs,
                 model_class,
                 model_kwargs,
                 optim_class,
                 optim_kwargs,
                 loss_fn,
                 scale_target=False,
                 metrics=None,
                 scheduler_class=None,
                 scheduler_kwargs=None,
                 mc_samples=1,
                 eval_mode='mode'):
        super().__init__(model_class=model_class,
                         model_kwargs=model_kwargs,
                         optim_class=optim_class,
                         optim_kwargs=optim_kwargs,
                         loss_fn=loss_fn,
                         scale_target=scale_target,
                         metrics=metrics,
                         scheduler_class=scheduler_class,
                         scheduler_kwargs=scheduler_kwargs)

        self.graph_module_class = graph_module_class
        self.graph_module_kwargs = graph_module_kwargs
        self.graph_module = self.graph_module_class(**self.graph_module_kwargs)
        self.mc_samples = mc_samples
        self.eval_mode = eval_mode

    def forward(self, *args, mode='forward', **kwargs):
        if mode == 'pred_only':
            connectivity = kwargs.pop('connectivity', None)
            if connectivity is not None:
                kwargs.update(**connectivity)
            return self.model(*args, **kwargs)
        if mode == 'graph_only':
            return self.graph_module(*args, **kwargs)
        if self.training or mode == 'sampling':
            connectivity = self.graph_module(*args, **kwargs)
            kwargs.update(**connectivity)
            return self.model(*args, **kwargs)

        if self.eval_mode == 'sampling':
            # if in inference mode, take the average of M MC samples
            outs = []
            for _ in range(self.mc_samples):
                out = self.forward(*args, **kwargs, mode='sampling')
                outs.append(out)
            return torch.stack(outs).mean(0)
        if self.eval_mode == 'mode':
            connectivity = self.graph_module(*args, **kwargs)['mean_graph']
            kwargs.update(**connectivity, disjoint=True, adj=None)
            return self.model(*args, **kwargs)


class SFGraphPredictor(LatentGraphPredictor):
    def __init__(self,
                 graph_module_class,
                 graph_module_kwargs,
                 model_class,
                 model_kwargs,
                 optim_class,
                 optim_kwargs,
                 loss_fn,
                 scale_target=False,
                 metrics=None,
                 scheduler_class=None,
                 scheduler_kwargs=None,
                 use_baseline=False,
                 sf_weight=1.,
                 mc_samples=1,
                 eval_mode='mode',
                 variance_reduced=True,
                 surrogate_lam=None):
        super().__init__(graph_module_class=graph_module_class,
                         graph_module_kwargs=graph_module_kwargs,
                         model_class=model_class,
                         model_kwargs=model_kwargs,
                         optim_class=optim_class,
                         optim_kwargs=optim_kwargs,
                         loss_fn=loss_fn,
                         scale_target=scale_target,
                         metrics=metrics,
                         scheduler_class=scheduler_class,
                         scheduler_kwargs=scheduler_kwargs,
                         mc_samples=mc_samples,
                         eval_mode=eval_mode,)

        self.sf_loss = MaskedScoreFuctionLoss(
            cost_fn=self.loss_fn.metric_fn,
            variance_reduced=variance_reduced,
            lam=surrogate_lam
        )

        self.use_baseline = use_baseline
        self.sf_weight = sf_weight

    def training_step(self, batch, batch_idx):

        y = batch.y
        mask = batch.mask

        k = self.mc_samples

        """if self.use_baseline == 'RLOO':
            y_hat_scaled_samples = []
            #y_hat_samples = []
            #score_samples = []

            y_hat_samples = []
            score_samples = []
            costs_k_samples = []

            for i in range(k):
                connectivity_i = self.predict_batch(batch,
                                                            preprocess=False,
                                                            postprocess=False,
                                                            mode='graph_only')
                edge_index_i = connectivity_i.pop('edge_index')
                edge_weight_i = connectivity_i.pop('edge_weight')
                mean_graph = connectivity_i.pop('mean_graph')
                score_samples.append(connectivity_i['ll'])
                with torch.no_grad():
                    ## USE TORCH NO GRAD FOR CALCULATING THE COSTS. DONT USE IT FOR RETURNING CONNECTIVITY_I.
                    conn_i = dict(
                        edge_index=edge_index_i,
                        edge_weight=edge_weight_i,
                        adj=None,
                        disjoint=True)
                    y_hat_scaled_i = self.predict_batch(batch,
                                                        preprocess=False,
                                                        postprocess=False,
                                                        forward_kwargs=dict(mode='pred_only', connectivity=conn_i))

                    y_hat_i = batch.transform['y'].inverse_transform(y_hat_scaled_i)
                    y_hat_samples.append(y_hat_i)

                y_scaled = batch.transform['y'].transform(y)    
                y_loss_i = y_scaled if self.scale_target else y
                y_hat_loss_i = y_hat_scaled_i if self.scale_target else y_hat_i
                    
                cost_i = torch.abs(y_hat_loss_i - y_loss_i)
                cost_i_masked = torch.where(mask, cost_i, torch.zeros_like(cost_i))
                costs_k_samples.append(cost_i_masked)

            # Now, compute the necessary tensors
            y_hat_samples_tensor = torch.stack(y_hat_samples, dim=0)
            score_samples_tensor = torch.stack(score_samples, dim=0)
            costs_k_samples_tensor = torch.stack(costs_k_samples, dim=0)

            # Compute LOO baselines for costs
            if k > 1:
                sum_of_all_k_costs = torch.sum(costs_k_samples_tensor, dim=0, keepdim=True)
                loo_baselines_values = (sum_of_all_k_costs - costs_k_samples_tensor) / (k - 1)
            else:
                loo_baselines_values = torch.zeros_like(costs_k_samples_tensor)

            self.sf_loss.reset()
            for i in range(k):
                # We need the cost to compute the graph loss, but its gradient is not tracked.
                self.sf_loss.update(score=score_samples_tensor[i],
                                    y_hat=costs_k_samples_tensor[i],
                                    y=y_loss_i,
                                    baseline=loo_baselines_values[i],
                                    mask=mask)

            graph_loss = self.sf_loss.compute()

            # For logging, we need the mean prediction loss, but it doesn't affect backprop.
            pred_loss = torch.mean(costs_k_samples_tensor)

            #self.train_metrics.update(y_hat_samples_tensor.mean(dim=0), y, mask)
            #self.log_metrics(self.train_metrics, batch_size=batch.batch_size)
            #self.log_loss('train', pred_loss, batch_size=batch.batch_size)
            #self.log_loss('graph', graph_loss, batch_size=batch.batch_size)

            print('**********************')

            for name, param in self.named_parameters():
                if param.grad is None and param.requires_grad:
                    print(f'Trainable parameter without gradient: {name}')

            print('pred_loss requires_grad:', pred_loss.requires_grad)
            print('graph_loss requires_grad:', graph_loss.requires_grad)
            print('score_0 requires_grad:', score_samples_tensor[0].requires_grad)
            print('cost_0 requires_grad:', costs_k_samples_tensor[0].requires_grad)
            print('y_b_0 requires_grad:', loo_baselines_values[0].requires_grad)

            print('**********************')

            if self.model_has_trainable_params():
                return pred_loss + self.sf_weight * graph_loss
            else:
                return self.sf_weight * graph_loss"""

        if self.use_baseline == 'rloo':
            y_hat_scaled_samples = []
            y_hat_samples = []
            score_samples = []
            costs_k_samples = []

            for i in range(k):
                connectivity_i = self.predict_batch(batch,
                                                            preprocess=False,
                                                            postprocess=False,
                                                            mode='graph_only')
                edge_index_i = connectivity_i.pop('edge_index')
                edge_weight_i = connectivity_i.pop('edge_weight')
                mean_graph = connectivity_i.pop('mean_graph')
                score_samples.append(connectivity_i['ll'])
                
                # Don't use torch.no_grad here - we need gradients for the cost computation!
                conn_i = dict(
                    edge_index=edge_index_i,
                    edge_weight=edge_weight_i,
                    adj=None,
                    disjoint=True)
                y_hat_scaled_i = self.predict_batch(batch,
                                                    preprocess=False,
                                                    postprocess=False,
                                                    forward_kwargs=dict(mode='pred_only', connectivity=conn_i))
                #print('y_hat_scaled_i requires grad:', y_hat_scaled_i.requires_grad)

                # Only detach when we don't need gradients
                #with torch.no_grad():
                #    y_hat_i = batch.transform['y'].inverse_transform(y_hat_scaled_i.detach())
                #    print('y_hat_i requires grad:', y_hat_i.requires_grad)
                #    y_hat_samples.append(y_hat_i)

                y_hat_i = batch.transform['y'].inverse_transform(y_hat_scaled_i)
                #print('y_hat_i requires grad:', y_hat_i.requires_grad)
                
                y_scaled = batch.transform['y'].transform(y)
                #print('scale_target:', self.scale_target)    
                y_loss_i = y_scaled if self.scale_target else y
                #y_hat_loss_i = y_hat_scaled_i if self.scale_target else y_hat_i.detach()
                y_hat_loss_i = y_hat_scaled_i if self.scale_target else y_hat_i
                y_hat_samples.append(y_hat_loss_i)
                #print('y_hat_scaled_i requires grad:', y_hat_scaled_i.requires_grad)
                #print('y_hat_loss_i requires grad:', y_hat_loss_i.requires_grad)
                    
                # CRITICAL: Keep gradients in the cost computation
                cost_i = torch.abs(y_hat_loss_i - y_loss_i)
                cost_i_masked = torch.where(mask, cost_i, torch.zeros_like(cost_i))
                #print('cost_i_masked requires grad:', cost_i_masked.requires_grad)
                costs_k_samples.append(cost_i_masked)

            # Rest of the computation...
            y_hat_samples_tensor = torch.stack(y_hat_samples, dim=0)
            score_samples_tensor = torch.stack(score_samples, dim=0)
            costs_k_samples_tensor = torch.stack(costs_k_samples, dim=0)

            # Compute LOO baselines for costs (keep this detached)
            if k > 1:
                with torch.no_grad():
                    sum_of_all_k_costs = torch.sum(costs_k_samples_tensor.detach(), dim=0, keepdim=True)
                    loo_baselines_values = (sum_of_all_k_costs - costs_k_samples_tensor.detach()) / (k - 1)
            else:
                loo_baselines_values = torch.zeros_like(costs_k_samples_tensor.detach())

            # Compute graph loss maintaining gradients
            total_loss = 0
            for i in range(k):
                # Compute the score function loss for each sample
                score_i = score_samples_tensor[i]
                #print('score_i requires grad:', score_i.requires_grad)
                cost_i = costs_k_samples_tensor[i]
                #print('cost_i requires grad:', cost_i.requires_grad)
                baseline_i = loo_baselines_values[i]

                # Reshape score to match the expected format in the original metric
                # The metric expects score in format [batch, 1, nodes, 1]
                score_reshaped = score_i.unsqueeze(1).unsqueeze(-1)  # [batch, nodes] -> [batch, 1, nodes, 1]
                
                # Manual score function computation with gradient flow
                if self.sf_loss.lam is None:
                    lam = 1 / score_i.size(-1)
                else:
                    lam = self.sf_loss.lam
                    
                cost_centered = cost_i - baseline_i  # baseline_i is already detached
                if self.sf_loss.variance_reduced:
                    #print('Cost centered shape:', cost_centered.shape)
                    #print('Score i shape:', score_i.shape)
                    loss_i = (cost_centered.detach() * score_reshaped + 
                     lam * cost_centered.detach() * score_reshaped.sum(-2, keepdims=True))
                else:
                    loss_i = cost_centered.detach() * score_reshaped.sum(-2, keepdims=True)
                
                total_loss += loss_i.sum()
            
            graph_loss = total_loss / k
            #pred_loss = torch.mean(costs_k_samples_tensor.detach())
            pred_loss = torch.mean(costs_k_samples_tensor)
            #print('pred_loss requires grad:', pred_loss.requires_grad)
            #print('graph_loss requires grad:', graph_loss.requires_grad)

            # Logging
            self.train_metrics.update(y_hat_samples_tensor.detach().mean(dim=0), y, mask)
            self.log_metrics(self.train_metrics, batch_size=batch.batch_size)
            self.log_loss('train', pred_loss, batch_size=batch.batch_size)
            #if y_b is not None:
            #    self.log_loss('train_baseline', b_loss, batch_size=batch.batch_size)
            self.log_loss('graph', graph_loss, batch_size=batch.batch_size)

            if self.model_has_trainable_params():
                return pred_loss + self.sf_weight * graph_loss
            else:
                return self.sf_weight * graph_loss

        if self.use_baseline == 'frechet':

            connectivity = self.predict_batch(batch,
                                            preprocess=False,
                                            postprocess=False,
                                            mode='graph_only')

            mean_graph = connectivity.pop('mean_graph')

            y_hat_scaled = self.predict_batch(batch,
                                            preprocess=False,
                                            postprocess=False,
                                            mode='pred_only',
                                            connectivity=connectivity)
            
            y_hat = batch.transform['y'].inverse_transform(y_hat_scaled)
            y_scaled = batch.transform['y'].transform(y)

            with torch.no_grad():

                edge_index = mean_graph['edge_index']
                edge_weight = mean_graph['edge_weight']

                conn = dict(
                    edge_index=edge_index,
                    edge_weight=edge_weight,
                    adj=None,
                    disjoint=True
                )
                y_b = self.predict_batch(batch,
                                        preprocess=False,
                                        postprocess=not self.scale_target,
                                        forward_kwargs=dict(
                                            mode='pred_only',
                                            connectivity=conn
                                        ))

            # Scale target and output, eventually
            if self.scale_target:
                y_hat_loss = y_hat_scaled
                y_loss = y_scaled
            else:
                y_hat_loss = y_hat                
                y_loss = y

            # Compute loss
            # Prediction loss
            pred_loss = self.loss_fn(y_hat_loss, y_loss, mask)
            if y_b is not None:
                b_loss = self.loss_fn(y_b, y_loss, mask)

            # Graph loss
            score = connectivity['ll']
            graph_loss = self.sf_loss(score=score,
                                    y_hat=y_hat_loss.detach(),
                                    y=y_loss,
                                    baseline=y_b,
                                    mask=mask)
            
            #print('pred_loss requires grad:', pred_loss.requires_grad)
            #print('graph_loss requires grad:', graph_loss.requires_grad)

            # Logging
            self.train_metrics.update(y_hat.detach(), y, mask)
            self.log_metrics(self.train_metrics, batch_size=batch.batch_size)
            self.log_loss('train', pred_loss, batch_size=batch.batch_size)
            if y_b is not None:
                self.log_loss('train_baseline', b_loss, batch_size=batch.batch_size)
            self.log_loss('graph', graph_loss, batch_size=batch.batch_size)

            if self.model_has_trainable_params():
                return pred_loss + self.sf_weight * graph_loss
            else:
                return self.sf_weight * graph_loss
            
        if self.use_baseline == 'reinforce':

            connectivity = self.predict_batch(batch,
                                            preprocess=False,
                                            postprocess=False,
                                            mode='graph_only')

            mean_graph = connectivity.pop('mean_graph')

            y_hat_scaled = self.predict_batch(batch,
                                            preprocess=False,
                                            postprocess=False,
                                            mode='pred_only',
                                            connectivity=connectivity)
            
            y_hat = batch.transform['y'].inverse_transform(y_hat_scaled)
            y_scaled = batch.transform['y'].transform(y)

            # Scale target and output, eventually
            if self.scale_target:
                y_hat_loss = y_hat_scaled
                y_loss = y_scaled
            else:
                y_hat_loss = y_hat                
                y_loss = y

            # Compute loss
            # Prediction loss
            pred_loss = self.loss_fn(y_hat_loss, y_loss, mask)

            # Graph loss
            score = connectivity['ll']
            y_b = None
            graph_loss = self.sf_loss(score=score,
                                    y_hat=y_hat_loss.detach(),
                                    y=y_loss,
                                    baseline=y_b,
                                    mask=mask)

            #print('pred_loss requires grad:', pred_loss.requires_grad)
            #print('graph_loss requires grad:', graph_loss.requires_grad)

            # Logging
            self.train_metrics.update(y_hat.detach(), y, mask)
            self.log_metrics(self.train_metrics, batch_size=batch.batch_size)
            self.log_loss('train', pred_loss, batch_size=batch.batch_size)
            self.log_loss('graph', graph_loss, batch_size=batch.batch_size)

            if self.model_has_trainable_params():
                return pred_loss + self.sf_weight * graph_loss
            else:
                return self.sf_weight * graph_loss

    def model_has_trainable_params(self):
        return any(p.requires_grad for p in self.model.parameters())