check_data.py - faz uma varredura no dataset para achar imagens corrompidas e checa a normalização das labels

find_and_fix_outliers.py - faz o tratamento(exclusão) de imagens e labels. ex: classe invalida, corrige cordenadas se possível, BBOX muito grande ou pequena de mais, remove duplicatas, labels se imagem e imagens corrompidas. As imagens e labels são movidas para a pasta bad_samples.

oversample_minority.py - como existe uma falta de amostras para as classes deframe, rust e hole que em comparação com dent tem bastante, foi necessário fazer um augmentation  no dataSet, aumentando o numero total de imagens:

    "class_counts": {
        "0": 2898,
        "1": 8814,
        "2": 6626,
        "3": 3453
    },


remove_invalid_labels.py - procura labels que não existe na data.yaml e exclui o labes e a imagem para não atrapalhar o aprendizado do modelo.

validate_yolo_dataset.py - gera um relatório com os problemas encontrados no dataset, os mesmos que o find_and_fix_outliers.py tenta corrigir.

yolo_train_2.py - treinamento do modelo, salva o modelo treinado como best.pt na pasta runs_train.

yolo_val.py - usa o modelo treinado para fazer a predição, mostra a porcentagem do mAP, e faz a predição de imagens pega no google na pasta google_images.

