import kagglehub

from recommender.config import Config

DATASET = "yasserh/instacart-online-grocery-basket-analysis-dataset"

if __name__ == "__main__":
    kagglehub.dataset_download(DATASET, output_dir=str(Config().data_dir))
