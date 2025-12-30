import sys
import time
import pickle
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, f1_score, classification_report

from app.common.config import Config
from app.common.logging_config import get_logger

logger = get_logger("training")


def load_data(config):
    logger.info(f"loading {config.train_data_path}")
    
    df = pd.read_csv(config.train_data_path)
    logger.info(f"loaded {len(df)} rows")
    
    df = df[[config.text_column, config.label_column]].copy()
    df.columns = ['text', 'label']
    
    df['label'] = df['label'].map(config.label_mapping)
    df = df.dropna()
    
    if config.sample_size and config.sample_size < len(df):
        logger.info(f"sampling {config.sample_size}")
        df = df.sample(n=config.sample_size, random_state=config.random_state)
    
    df['text'] = df['text'].astype(str)
    
    logger.info(f"dataset size: {len(df)}")
    
    return df


def train(config, df):
    logger.info("training...")
    
    X_train, X_test, y_train, y_test = train_test_split(
        df['text'], df['label'],
        test_size=config.test_size,
        random_state=config.random_state,
        stratify=df['label']
    )
    
    logger.info(f"train {len(X_train)}, test {len(X_test)}")
    
    t0 = time.time()
    vectorizer = TfidfVectorizer(
        max_features=config.tfidf_max_features,
        ngram_range=config.tfidf_ngram_range,
        min_df=config.tfidf_min_df,
        max_df=config.tfidf_max_df,
        strip_accents='unicode',
        lowercase=True,
    )
    
    X_train_vec = vectorizer.fit_transform(X_train)
    X_test_vec = vectorizer.transform(X_test)
    logger.info(f"tfidf done {time.time()-t0:.1f}s, vocab {len(vectorizer.vocabulary_)}")
    
    t0 = time.time()
    clf = LogisticRegression(
        C=config.classifier_c,
        max_iter=config.classifier_max_iter,
        solver='lbfgs',
        n_jobs=-1,
        random_state=config.random_state,
    )
    clf.fit(X_train_vec, y_train)
    logger.info(f"fit done {time.time()-t0:.1f}s")
    
    y_pred = clf.predict(X_test_vec)
    acc = accuracy_score(y_test, y_pred)
    f1 = f1_score(y_test, y_pred)
    
    logger.info(f"accuracy {acc:.4f}, f1 {f1:.4f}")
    print(classification_report(y_test, y_pred))
    
    return vectorizer, clf, {'accuracy': acc, 'f1': f1, 'samples': len(X_train)}


def save_model(config, vectorizer, model):
    config.models_dir.mkdir(parents=True, exist_ok=True)
    
    with open(config.vectorizer_path, 'wb') as f:
        pickle.dump(vectorizer, f)
    logger.info(f"saved {config.vectorizer_path}")
    
    with open(config.model_path, 'wb') as f:
        pickle.dump(model, f)
    logger.info(f"saved {config.model_path}")


def main():
    logger.info("starting training")
    
    config = Config()
    
    if not config.train_data_path.exists():
        logger.error(f"data not found {config.train_data_path}")
        sys.exit(1)
    
    start = time.time()
    
    df = load_data(config)
    vectorizer, model, metrics = train(config, df)
    save_model(config, vectorizer, model)
    
    logger.info(f"done in {time.time()-start:.1f}s, acc={metrics['accuracy']:.4f} f1={metrics['f1']:.4f}")
    
    return metrics


if __name__ == "__main__":
    main()
