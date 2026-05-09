import argparse
import os
from src.helper import *
import torch
from experiment.experiment import Experiment
from src.helper import *
# from torchinfo import summary

def main():
    SEED = 42
    set_seed(SEED)
    SOURCE_FLAG = False
    TARGET_FLAG = False

    clean_log_file(__file__)
    
    parser = argparse.ArgumentParser()
    parser.add_argument("--design_data_path", type=str, required=True, help="Path to the design data file")
    parser.add_argument("--target_data_path", type=str, required=True, help="Path to the target data file")
    parser.add_argument("--config_path", type=str, required=True, help="Path to the config file")
    parser.add_argument("--circuit_name", type=str, required=True, help="Name of the circuit")

    args = parser.parse_args()
    os.makedirs('./results', exist_ok=True)
    os.makedirs('./model_weight', exist_ok=True)

    design_data_path = args.design_data_path
    target_data_path = args.target_data_path
    config_path = args.config_path
    circuit_name = args.circuit_name

    config = load_config(config_path)
    device = get_device()
    logger = get_logger("experiment.log")

    model_name = os.path.basename(config_path).split('.')[0]
    model_params = config['model_params']
    training_params = config['training_params']

    device = get_device()
    
    criterion_mse = torch.nn.MSELoss()
    criterion_mae = torch.nn.L1Loss()
    num_epochs = int(training_params['num_epochs'])
    k_folds = int(training_params['k_fold'])
    batch_size = int(training_params['batch_size'])
    alpha = float(training_params['alpha'])
    experiment = Experiment(design_data_path, target_data_path, device, logger)
    
    design_data_path_lst = design_data_path.split('/')
    for i in design_data_path_lst:
        if 'source' == i.lower():
            SOURCE_FLAG = True
            break
        elif 'target' == i.lower():
            TARGET_FLAG = True
            break
            
    if SOURCE_FLAG and not TARGET_FLAG:
        
        model = get_model(model_name, model_params, device, circuit_name=circuit_name)

        all_train_loss, all_val_loss, r2_lst, all_parameter_loss_lst = experiment.train_model(model=model, 
                                                            criterion_mse=criterion_mse,
                                                            criterion_mae=criterion_mae,
                                                            num_epochs=num_epochs,
                                                            k_folds=k_folds,
                                                            batch_size=batch_size,
                                                            lr = float(training_params['learning_rate']),
                                                            weight_decay = float(training_params['weight_decay']),
                                                            lr_decay_step = int(training_params['lr_decay_step']),
                                                            alpha=alpha,
                                                            model_params = model_params,
                                                            model_name = model_name,
                                                            circuit_name=circuit_name)
        parameter_message, r2_message = calculate_report_message(all_parameter_loss_lst, r2_lst)
        if model_name == 'ANN_base' or model_name == 'ResANN_base' or model_name == 'ANN_embedding' or model_name == 'ResANN_embedding':
            tmp_model_name = model_name + '_' + circuit_name + '_'+ str(model_params['hidden_dim'])
        elif model_name == 'Multihead_Attention_Model' or model_name == 'MSA_ANN':
            tmp_model_name = model_name + '_' + circuit_name + '_' + str(model_params['num_heads']) + '_' + str(model_params['merge_hidden_dim']) + '_' + str(model_params['output_hidden_dim'])
        elif model_name == 'MhA_ANN':
            tmp_model_name = model_name + '_' + circuit_name + '_' + str(model_params['num_heads']) + '_' + str(model_params['merge_hidden_dim']) + '_' + str(model_params['output_hidden_dim']) + '_' + str(model_params['feature_engineering_dim'])
        logger.info(f"GREEN: {tmp_model_name} source loss result: slewrate_pos loss: {parameter_message[0]:.4f} +- {parameter_message[5]:.4f}, dc_gain loss: {parameter_message[1]:.4f} +- {parameter_message[6]:.4f}, ugf loss: {parameter_message[2]:.4f} +- {parameter_message[7]:.4f}, phase_margin loss: {parameter_message[3]:.4f} +- {parameter_message[8]:.4f}, cmrr loss: {parameter_message[4]:.4f} +- {parameter_message[9]:.4f}")
        logger.info(f"GREEN: {tmp_model_name} source r2 result: slewrate_pos r2: {r2_message[0]:.4f} +- {r2_message[5]:.4f}, dc_gain r2: {r2_message[1]:.4f} +- {r2_message[6]:.4f}, ugf r2: {r2_message[2]:.4f} +- {r2_message[7]:.4f}, phase_margin r2: {r2_message[3]:.4f} +- {r2_message[8]:.4f}, cmrr r2: {r2_message[4]:.4f} +- {r2_message[9]:.4f}")
        plot_loss_curve('source', all_train_loss, all_val_loss, num_epochs, k_folds)
        if model_name == 'ANN_base' or model_name == 'ResANN_base':
            write_experiment_result(model_name + '_' + circuit_name + '_' + str(model_params['hidden_dim']), 'source', parameter_message, r2_message, all_train_loss, all_val_loss)
        elif model_name == 'ANN_embedding' or model_name == 'ResANN_embedding':
            write_experiment_result(f'{model_name}_{circuit_name}_{str(model_params['hidden_dim'])}_{model_params['embedding_dim']}', 'source', parameter_message, r2_message, all_train_loss, all_val_loss)
        elif model_name == 'Multihead_Attention_Model' or model_name == 'MhA_ANN' or model_name == 'MSA_ANN':
            write_experiment_result(tmp_model_name, 'source', parameter_message, r2_message, all_train_loss, all_val_loss)
    
    elif not SOURCE_FLAG and TARGET_FLAG:
        try:
            model = get_model(model_name,model_params, device, circuit_name=circuit_name)
        except:
            logger.info(f"RED: {model_name + '_' + str(model_params['hidden_dim'])} weight file not found")
            raise FileNotFoundError(f"{model_name + '_' + str(model_params['hidden_dim'])} weight file not found")
        if 'ANN_' in model_name or 'ResANN_' in model_name or 'MSA_ANN' in model_name:
            freeze_direction = int(model_params['freeze_direction'])
            freeze_layers = int(model_params['freeze_layers'])
            model.freeze_layer(freeze_direction, freeze_layers)
        all_train_loss, all_val_loss, r2_lst, all_parameter_loss_lst = experiment.train_model(model=model, 
                                                            criterion_mse=criterion_mse,
                                                            criterion_mae=criterion_mae,
                                                            num_epochs=num_epochs,
                                                            k_folds=k_folds,
                                                            batch_size=batch_size,
                                                            lr = float(training_params['learning_rate']),
                                                            weight_decay = float(training_params['weight_decay']),
                                                            lr_decay_step = int(training_params['lr_decay_step']),
                                                            alpha=alpha,
                                                            model_name = model_name,
                                                            circuit_name = circuit_name,
                                                            model_params = model_params)
        parameter_message, r2_message = calculate_report_message(all_parameter_loss_lst, r2_lst)
        if model_name.startswith('ANN') or model_name.startswith('ResANN'):
            logger.info(f"GREEN: {model_name + '_' + circuit_name + '_' + str(model_params['hidden_dim'])} target loss result: slewrate_pos loss: {parameter_message[0]:.4f} +- {parameter_message[5]:.4f}, dc_gain loss: {parameter_message[1]:.4f} +- {parameter_message[6]:.4f}, ugf loss: {parameter_message[2]:.4f} +- {parameter_message[7]:.4f}, phase_margin loss: {parameter_message[3]:.4f} +- {parameter_message[8]:.4f}, cmrr loss: {parameter_message[4]:.4f} +- {parameter_message[9]:.4f}")
            logger.info(f"GREEN: {model_name + '_' + circuit_name + '_'+str(model_params['hidden_dim'])} target r2 result: slewrate_pos r2: {r2_message[0]:.4f} +- {r2_message[5]:.4f}, dc_gain r2: {r2_message[1]:.4f} +- {r2_message[6]:.4f}, ugf r2: {r2_message[2]:.4f} +- {r2_message[7]:.4f}, phase_margin r2: {r2_message[3]:.4f} +- {r2_message[8]:.4f}, cmrr r2: {r2_message[4]:.4f} +- {r2_message[9]:.4f}")
        elif model_name.startswith('Multihead_Attention_Model') or model_name.startswith('MhA_ANN'):
            logger.info(f"GREEN: {model_name}_{circuit_name}_{str(model_params['num_heads'])}_{str(model_params['merge_hidden_dim'])}_{model_params['output_hidden_dim']}' target loss result: slewrate_pos loss: {parameter_message[0]:.4f} +- {parameter_message[5]:.4f}, dc_gain loss: {parameter_message[1]:.4f} +- {parameter_message[6]:.4f}, ugf loss: {parameter_message[2]:.4f} +- {parameter_message[7]:.4f}, phase_margin loss: {parameter_message[3]:.4f} +- {parameter_message[8]:.4f}, cmrr loss: {parameter_message[4]:.4f} +- {parameter_message[9]:.4f}")
            logger.info(f"GREEN: {model_name}_{circuit_name}_{str(model_params['num_heads'])}_{str(model_params['merge_hidden_dim'])}_{model_params['output_hidden_dim']}' target r2 result: slewrate_pos r2: {r2_message[0]:.4f} +- {r2_message[5]:.4f}, dc_gain r2: {r2_message[1]:.4f} +- {r2_message[6]:.4f}, ugf r2: {r2_message[2]:.4f} +- {r2_message[7]:.4f}, phase_margin r2: {r2_message[3]:.4f} +- {r2_message[8]:.4f}, cmrr r2: {r2_message[4]:.4f} +- {r2_message[9]:.4f}")
        plot_loss_curve('target', all_train_loss, all_val_loss, num_epochs, k_folds)
        if model_name == 'ANN_base' or model_name == 'ResANN_base':
            write_experiment_result(model_name + '_' + circuit_name + '_' + str(model_params['hidden_dim']), 'target', parameter_message, r2_message, all_train_loss, all_val_loss, freeze_direction = freeze_direction, freeze_layers = freeze_layers)
        elif model_name == 'ANN_embedding' or model_name == 'ResANN_embedding':
            write_experiment_result(f'{model_name}_{circuit_name}_{str(model_params['hidden_dim'])}_{model_params['embedding_dim']}', 'target', parameter_message, r2_message, all_train_loss, all_val_loss, freeze_direction = freeze_direction, freeze_layers = freeze_layers)
        elif model_name == 'Multihead_Attention_Model':
            write_experiment_result(f'{model_name}_{circuit_name}_{str(model_params['num_heads'])}_{str(model_params['merge_hidden_dim'])}_{model_params['output_hidden_dim']}', 'target', parameter_message, r2_message, all_train_loss, all_val_loss)
        elif model_name == 'MhA_ANN':
            write_experiment_result(f'{model_name}_{circuit_name}_{str(model_params['num_heads'])}_{str(model_params['merge_hidden_dim'])}_{model_params['output_hidden_dim']}_{model_params['feature_engineering_dim']}', 'target', parameter_message, r2_message, all_train_loss, all_val_loss)
        elif model_name == 'MSA_ANN':
            write_experiment_result(f'{model_name}_{circuit_name}_{str(model_params['num_heads'])}_{str(model_params['merge_hidden_dim'])}_{model_params['output_hidden_dim']}', 'target', parameter_message, r2_message, all_train_loss, all_val_loss, freeze_direction = freeze_direction, freeze_layers = freeze_layers)
    else:
        logger.info("RED: design_data_path must contain 'source' or 'target'")
        raise ValueError("design_data_path must contain 'source' or 'target'")

if __name__ == '__main__':
    main()