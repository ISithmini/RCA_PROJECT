import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
import joblib
import json
import warnings
from typing import Dict, List, Union, Optional

warnings.filterwarnings('ignore')


class ProductionRCAInferenceEngine:

    def __init__(self, 
                 model_path: str = 'rca_final_model.pth',
                 config_path: str = 'rca_config.json',
                 scalers_path: str = 'rca_scalers.joblib',
                 encoders_path: str = 'rca_label_encoders.joblib',
                 feature_groups_path: str = 'rca_feature_groups.joblib'):
        self.device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
        self.is_loaded = False
        
        try:
            self._load_model_components(model_path, config_path, scalers_path, 
                                      encoders_path, feature_groups_path)
            self.is_loaded = True
            print(f"RCA Model loaded successfully on {self.device}")
        except Exception as e:
            print(f"Failed to load RCA model: {str(e)}")
            raise
    
    def _load_model_components(self, model_path, config_path, scalers_path, 
                              encoders_path, feature_groups_path):
        
        with open(config_path, 'r') as f:
            self.config = json.load(f)
        
        self.scalers = joblib.load(scalers_path)
        self.label_encoders = joblib.load(encoders_path)
        self.feature_groups = joblib.load(feature_groups_path)
        
        from rca_model import MultiModalRootCauseAnalysisNetwork
        
        self.model = MultiModalRootCauseAnalysisNetwork(
            modality_input_dimensions=self.config['modality_input_dimensions'],
            num_fault_classes=self.config['num_fault_classes'],
            num_service_classes=self.config['num_service_classes'],
            hidden_dimension=self.config['hidden_dimension'],
            dropout_rate=self.config['dropout_rate'],
            l1_regularization=self.config['l1_regularization'],
            l2_regularization=self.config['l2_regularization'],
            noise_std=self.config['noise_std']
        )
        
        self.model.load_state_dict(torch.load(model_path, map_location=self.device))
        self.model.to(self.device)
        self.model.eval()
    
    def predict_rca(self, 
                   metrics_data: Union[List, np.ndarray],
                   logs_data: Union[List, np.ndarray], 
                   traces_data: Union[List, np.ndarray],
                   infrastructure_data: Union[List, np.ndarray],
                   return_confidence: bool = True,
                   return_attention: bool = False) -> Dict:
        
        if not self.is_loaded:
            return {
                'status': 'error',
                'message': 'Model not loaded properly',
                'fault_type': None,
                'root_service': None
            }
        
        try:
            processed_data = self._prepare_input_data(
                metrics_data, logs_data, traces_data, infrastructure_data
            )
            
            prediction_result = self._execute_inference(
                processed_data, return_confidence, return_attention
            )
            
            return {
                'status': 'success',
                'message': 'Prediction completed successfully',
                **prediction_result
            }
            
        except Exception as e:
            return {
                'status': 'error', 
                'message': f'Prediction failed: {str(e)}',
                'fault_type': None,
                'root_service': None
            }
    
    def _prepare_input_data(self, metrics_data, logs_data, traces_data, infrastructure_data):

        input_arrays = {
            'metrics': np.array(metrics_data, dtype=np.float32).reshape(1, -1),
            'logs': np.array(logs_data, dtype=np.float32).reshape(1, -1),
            'traces': np.array(traces_data, dtype=np.float32).reshape(1, -1),
            'infrastructure': np.array(infrastructure_data, dtype=np.float32).reshape(1, -1)
        }
        
        processed_arrays = {}
        for modality, data_array in input_arrays.items():
            expected_features = self.config['modality_input_dimensions'][modality]
            current_features = data_array.shape[1]
            
            if current_features < expected_features:
                padding = np.zeros((1, expected_features - current_features), dtype=np.float32)
                data_array = np.concatenate([data_array, padding], axis=1)
            elif current_features > expected_features:
                data_array = data_array[:, :expected_features]
            
            if self.scalers[modality] is not None:
                processed_arrays[modality] = self.scalers[modality].transform(data_array)
            else:
                processed_arrays[modality] = data_array
        
        return processed_arrays
    
    def _execute_inference(self, processed_data, return_confidence, return_attention):
        
        tensor_inputs = {}
        for modality, data_array in processed_data.items():
            tensor_inputs[modality] = torch.FloatTensor(data_array).to(self.device)
        
        with torch.no_grad():
            model_outputs = self.model(
                tensor_inputs['metrics'],
                tensor_inputs['logs'], 
                tensor_inputs['traces'],
                tensor_inputs['infrastructure']
            )
            
            _, fault_pred_idx = torch.max(model_outputs['fault_logits'], 1)
            _, service_pred_idx = torch.max(model_outputs['service_logits'], 1)
            
            fault_type = self.label_encoders['fault_type'].inverse_transform([fault_pred_idx.cpu().item()])[0]
            root_service = self.label_encoders['root_service'].inverse_transform([service_pred_idx.cpu().item()])[0]
            
            result = {
                'fault_type': str(fault_type),
                'root_service': str(root_service)
            }
            
            if return_confidence:
                fault_probs = F.softmax(model_outputs['fault_logits'], dim=1)
                service_probs = F.softmax(model_outputs['service_logits'], dim=1)
                
                result['fault_confidence'] = float(fault_probs[0, fault_pred_idx].cpu().item())
                result['service_confidence'] = float(service_probs[0, service_pred_idx].cpu().item())
            
            if return_attention:
                result['attention_weights'] = model_outputs['attention_weights'][0].cpu().numpy().tolist()
            
            return result
    
    def predict_batch_rca(self, batch_data: List[Dict]) -> List[Dict]:

        
        results = []
        for i, sample in enumerate(batch_data):
            try:
                prediction = self.predict_rca(
                    metrics_data=sample['metrics'],
                    logs_data=sample['logs'],
                    traces_data=sample['traces'], 
                    infrastructure_data=sample['infrastructure'],
                    return_confidence=True,
                    return_attention=False
                )
                prediction['sample_id'] = i
                results.append(prediction)
                
            except Exception as e:
                results.append({
                    'sample_id': i,
                    'status': 'error',
                    'message': f'Sample {i} failed: {str(e)}',
                    'fault_type': None,
                    'root_service': None
                })
        
        return results
    
    def get_model_info(self) -> Dict:
        """Get information about the loaded model."""
        if not self.is_loaded:
            return {'status': 'error', 'message': 'Model not loaded'}
        
        return {
            'status': 'success',
            'model_parameters': self.config['model_parameters'],
            'hidden_dimension': self.config['hidden_dimension'],
            'num_fault_classes': self.config['num_fault_classes'],
            'num_service_classes': self.config['num_service_classes'],
            'input_dimensions': self.config['modality_input_dimensions'],
            'device': str(self.device),
            'fault_types': list(self.label_encoders['fault_type'].classes_),
            'service_types': list(self.label_encoders['root_service'].classes_)
        }
    
    def health_check(self) -> Dict:
        """Perform health check for deployment monitoring."""
        try:
            # Test with dummy data
            dummy_metrics = np.random.normal(0.5, 0.1, 10).tolist()
            dummy_logs = np.random.normal(0.3, 0.1, 10).tolist()
            dummy_traces = np.random.normal(0.7, 0.1, 10).tolist()
            dummy_infra = np.random.normal(0.4, 0.1, 10).tolist()
            
            test_prediction = self.predict_rca(
                dummy_metrics, dummy_logs, dummy_traces, dummy_infra,
                return_confidence=False, return_attention=False
            )
            
            if test_prediction['status'] == 'success':
                return {
                    'status': 'healthy',
                    'message': 'RCA model is functioning correctly',
                    'model_loaded': True,
                    'device': str(self.device)
                }
            else:
                return {
                    'status': 'unhealthy',
                    'message': 'RCA model test prediction failed',
                    'model_loaded': self.is_loaded,
                    'device': str(self.device)
                }
                
        except Exception as e:
            return {
                'status': 'unhealthy',
                'message': f'Health check failed: {str(e)}',
                'model_loaded': self.is_loaded,
                'device': str(self.device)
            }


def example():
    """Example of production deployment usage."""
    print("\n" + "="*70)
    print("PRODUCTION RCA DEPLOYMENT EXAMPLE")
    print("="*70)
    
    try:
        rca_engine = ProductionRCAInferenceEngine()
        
        health = rca_engine.health_check()
        print(f"🏥 Health Check: {health['status']} - {health['message']}")
        
        model_info = rca_engine.get_model_info()
        if model_info['status'] == 'success':
            print(f"Model Info:")
            print(f"   Parameters: {model_info['model_parameters']:,}")
            print(f"   Fault Classes: {model_info['num_fault_classes']}")
            print(f"   Service Classes: {model_info['num_service_classes']}")
            print(f"   Device: {model_info['device']}")
        
        print(f"\nSingle Prediction Example:")
        
        # Example input data (replace with real values)
        metrics = [0.85, 0.92, 0.78, 0.64, 0.71, 0.88, 0.56, 0.93, 0.67, 0.82]
        logs = [0.23, 0.45, 0.12, 0.78, 0.34, 0.56, 0.89, 0.21, 0.67, 0.43]
        traces = [0.67, 0.89, 0.34, 0.12, 0.95, 0.23, 0.78, 0.45, 0.61, 0.83]
        infrastructure = [0.56, 0.78, 0.23, 0.91, 0.45, 0.67, 0.32, 0.84, 0.59, 0.72]
        
        prediction = rca_engine.predict_rca(
            metrics_data=metrics,
            logs_data=logs,
            traces_data=traces,
            infrastructure_data=infrastructure,
            return_confidence=True,
            return_attention=False
        )
        
        if prediction['status'] == 'success':
            print(f"✅ Prediction: {prediction['fault_type']} | {prediction['root_service']}")
            print(f"   Fault Confidence: {prediction['fault_confidence']:.3f}")
            print(f"   Service Confidence: {prediction['service_confidence']:.3f}")
        else:
            print(f"Prediction failed: {prediction['message']}")
        
        print(f"\nBatch Prediction Example:")
        
        batch_input = [
            {
                'metrics': [0.85, 0.92, 0.78, 0.64, 0.71],
                'logs': [0.23, 0.45, 0.12, 0.78, 0.34],
                'traces': [0.67, 0.89, 0.34, 0.12, 0.95],
                'infrastructure': [0.56, 0.78, 0.23, 0.91, 0.45]
            },
            {
                'metrics': [0.45, 0.67, 0.89, 0.23, 0.56],
                'logs': [0.78, 0.34, 0.91, 0.12, 0.67],
                'traces': [0.23, 0.89, 0.45, 0.78, 0.34],
                'infrastructure': [0.67, 0.23, 0.91, 0.45, 0.78]
            }
        ]
        
        batch_results = rca_engine.predict_batch_rca(batch_input)
        print(f"   Processed {len(batch_results)} samples:")
        for result in batch_results:
            if result['status'] == 'success':
                print(f"     Sample {result['sample_id']}: {result['fault_type']} | {result['root_service']}")
            else:
                print(f"     Sample {result['sample_id']}: Failed - {result['message']}")
        
    except Exception as e:
        print(f"Deployment example failed: {str(e)}")
        print("   Make sure model files exist by running the training pipeline first.")
    
    print("="*70)

if __name__ == "__main__":
    # Run deployment examples
    example()