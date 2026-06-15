MODEL_REGISTRY = {
    'Friday-Botnet': ['data/cleaned/Friday-Botnet.csv', 'results/Friday-Botnet/3.0.0/'],
    'Friday-DDos': ['data/cleaned/Friday-DDos.csv', 'results/Friday-DDos/1.0.0/'],
    'Friday-PortScan': ['data/cleaned/Friday-PortScan.csv', 'results/Friday-PortScan/2.0.0/'],
    'Thursday-Infiltration': ['data/cleaned/Thursday-Infiltration.csv', 'results/Thursday-Infiltration/5.0.0/'],
    'Thursday-WebAttacks': ['data/cleaned/Thursday-WebAttacks.csv', 'results/Thursday-WebAttacks/6.0.0/'],
    'Tuesday-BruteForce': ['data/cleaned/Tuesday-BruteForce.csv', 'results/Tuesday-BruteForce/7.0.0/'],
    'Wednesday-DoS': ['data/cleaned/Wednesday-DoS.csv', 'results/Wednesday-DoS/8.0.0/']
}

def update_registry(model_name, new_model_path):
    if model_name in MODEL_REGISTRY:
        MODEL_REGISTRY[model_name].append(new_model_path)
        print(f'Registry updated: {model_name} -> {new_model_path}')
        return MODEL_REGISTRY[model_name][-1]
    else:
        print(f'Warning: Model {model_name} not found in registry')
        return None