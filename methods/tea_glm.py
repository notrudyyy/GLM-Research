import numpy as np
from sklearn.decomposition import PCA
import torch
from tqdm import tqdm

from .base import BaseMethod
from dataloader.node_negative_loader import NodeNegativeLoader

class TeaGLM(BaseMethod):
    def __init__(self, name, gnn, llm, device):
        super().__init__(name, gnn, llm)
        self.device = device
        self.get_pc()
        
    def get_pc(self):
        llama_embeds = self.llm.get_input_embeddings().weight.data

        numpy_matrix = llama_embeds.numpy()

        pca = PCA(n_components=400)
        pca.fit(numpy_matrix)

        explained_variance_ratio = pca.explained_variance_ratio_

        ratio_sum = 0
        for i, ratio in enumerate(explained_variance_ratio):
            ratio_sum += ratio
        print(ratio_sum)

        components = pca.components_

        components_float16 = components.astype(np.float16)

        tensor_components_float16 = torch.tensor(components_float16)
        torch.save(tensor_components_float16, './PCA_1000_pc_llama.pt')

    
    def create_input(self, data):
        raise NotImplementedError
        
    def _one_step_train_gnn(self, data, optimizer, criterion):
        model = self.gnn
        args = self.args
        all_principal_component = torch.load('./PCA_1000_pc_llama.pt').to(self.device, dtype=torch.bfloat16)
        
        fans_out = [int(i) for i in args.fan_out.split(',')]
        assert len(fans_out) == args.num_layers
        
        train_loader = NodeNegativeLoader(
            data,
            batch_size=args.batch_size,
            shuffle=True,
            neg_ratio=args.num_negs,
            num_neighbors=fans_out,
            mask_feat_ratio_1=args.drop_feature_rate_1,
            mask_feat_ratio_2=args.drop_feature_rate_2,
            drop_edge_ratio_1=args.drop_edge_rate_1,
            drop_edge_ratio_2=args.drop_edge_rate_2,
        )
        model.train()
        total_loss = 0
        total_ins_loss = 0
        total_con_loss = 0

        pbar = tqdm(total=len(train_loader))
        for step, (ori_graph, view_1, view_2) in enumerate(train_loader):
            ori_graph, view_1, view_2 = ori_graph.to(self.device), view_1.to(self.device), view_2.to(self.device)

            optimizer.zero_grad()

            z1 = model(view_1.x, view_1.edge_index)[view_1.node_label_index]
            z2 = model(view_2.x, view_2.edge_index)[view_2.node_label_index]

            proj_z1 = model.projection(z1)
            proj_z2 = model.projection(z2)

            # proj_z1 = z1
            # proj_z2 = z2

            if args.self_tp:
                principal_component = all_principal_component[ori_graph.raw_nodes]
            else:
                principal_component = all_principal_component

            if args.use_tp:
                # loss, ins_loss, align_loss, contrast_loss = criterion(z1, z2, proj_z1, proj_z2, principal_component)
                loss, ins_loss, contrast_loss = criterion(z1, z2, proj_z1, proj_z2, principal_component)
                total_ins_loss += ins_loss * proj_z1.shape[0]
                total_con_loss += contrast_loss * proj_z1.shape[0]
                total_loss += (ins_loss + contrast_loss) * proj_z1.shape[0]
            else:
                loss = criterion(proj_z1, proj_z2)
                total_loss += loss.data.item() * proj_z1.shape[0]

            loss.backward()
            optimizer.step()

            if step % args.log_every == 0:
                if args.use_tp:
                    print('Step {:05d} | Loss {:.4f} | Instance Loss {:.4f} | Contrastive Loss {:.4f}'.format(step, loss.item(), ins_loss, contrast_loss))
                else:  
                    print('Step {:05d} | Loss {:.4f}'.format(step, loss.item()))
            pbar.update()
        pbar.close()
        total_mean_loss = total_loss / data.x.shape[0]
        total_mean_instance_loss = total_ins_loss / data.x.shape[0]
        total_mean_contrastive_loss = total_con_loss / data.x.shape[0]

        return total_mean_loss, total_mean_instance_loss, total_mean_contrastive_loss
    
    def train_gnn(self, data, n_epochs, optimizer, criterion):
        no_increase = 0
        best_loss = 1000000000
        for epoch in range(n_epochs):
            loss, ins_loss, con_loss = self._one_step_train_gnn(data, optimizer, criterion)
            print(f'Epoch {epoch} | Loss: {loss} | Instance Loss: {ins_loss} | Contrastive Loss: {con_loss}')
            if loss < best_loss:
                best_loss = loss
                no_increase = 0
                torch.save(self.gnn.state_dict(), f'./saved_model/GraphSAGE_cora_1000_tp_run.pth')
            else:
                no_increase += 1
                if no_increase > self.args.patience:
                    break
    
    def train_llm(self, data):
        raise NotImplementedError
    
    def train_projector(self, data):
        raise NotImplementedError