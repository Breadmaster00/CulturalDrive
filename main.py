import pandas as pd
import numpy as np
import tensorflow as tf
from keras.models import Sequential, load_model
from keras.layers import Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from keras.regularizers import l2
from sklearn.model_selection import train_test_split, StratifiedKFold
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from scipy.optimize import minimize_scalar
import pickle
import os
from datetime import datetime
import matplotlib.pyplot as plt
import seaborn as sns
from imblearn.over_sampling import SMOTE
import warnings
warnings.filterwarnings('ignore')

# Конфигурация
class Config:
    MODEL_PATH = 'price_optimizer_nn_model.h5'
    SCALER_PATH = 'scaler.pkl'
    FEATURE_COLUMNS = [
        'distance_in_meters', 'duration_in_seconds', 'pickup_in_meters', 'pickup_in_seconds',
        'price_start_local', 'price_bid_local', 'driver_rating',
        'hour', 'day_of_week', 'month', 'carname_encoded', 'carmodel_encoded', 'platform_encoded',
        'price_ratio', 'distance_per_minute', 'pickup_time_ratio'
    ]
    REQUIRED_COLUMNS = [
        'order_timestamp', 'distance_in_meters', 'duration_in_seconds', 
        'pickup_in_meters', 'pickup_in_seconds', 'price_start_local', 
        'price_bid_local', 'driver_rating', 'carname', 'carmodel', 
        'platform', 'is_done'
    ]
    CATEGORICAL_COLUMNS = ['carname', 'carmodel', 'platform']
    DATA_PATH = 'train.csv'
    VISUALIZATION_DIR = 'visualizations'
    USE_SMOTE = True
    NN_EPOCHS = 200
    NN_BATCH_SIZE = 256
    NN_LEARNING_RATE = 0.001
    NN_HIDDEN_LAYERS = [1024, 512, 258, 128, 64, 32]
    NN_DROPOUT_RATE = 0.2

# Обработчик данных
class DataProcessor:
    def __init__(self):
        self.label_encoders = {}
        self.price_stats = {}
        self.scaler = StandardScaler()
        self.is_scaler_fitted = False
        os.makedirs(Config.VISUALIZATION_DIR, exist_ok=True)
    
    def prepare_features(self, df):
        df = df.copy()
        
        print("🔍 Анализ данных из CSV...")
        print(f"Исходный размер данных: {df.shape}")
        
        missing_columns = [col for col in Config.REQUIRED_COLUMNS if col not in df.columns]
        if missing_columns:
            print(f"❌ Отсутствуют колонки: {missing_columns}")
            return None
        
        try:
            df['order_timestamp'] = pd.to_datetime(df['order_timestamp'])
            df['hour'] = df['order_timestamp'].dt.hour
            df['day_of_week'] = df['order_timestamp'].dt.dayofweek
            df['month'] = df['order_timestamp'].dt.month
        except Exception as e:
            print(f"❌ Ошибка преобразования дат: {e}")
            return None
        
        # Дополнительный feature engineering
        df['price_ratio'] = df['price_bid_local'] / df['price_start_local'].clip(lower=1)
        df['distance_per_minute'] = df['distance_in_meters'] / (df['duration_in_seconds'] / 60).clip(lower=1)
        df['pickup_time_ratio'] = df['pickup_in_seconds'] / df['duration_in_seconds'].clip(lower=1)
        
        for col in Config.CATEGORICAL_COLUMNS:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df[col] = df[col].fillna('unknown')
                self.label_encoders[col].fit(df[col])
            
            df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col])
        
        df['is_done'] = df['is_done'].map({'done': 1, 'cancel': 0})
        
        self.price_stats = {
            'min_price': df['price_bid_local'].min(),
            'max_price': df['price_bid_local'].max(),
            'mean_price': df['price_bid_local'].mean(),
            'std_price': df['price_bid_local'].std(),
            'q25': df['price_bid_local'].quantile(0.25),
            'q75': df['price_bid_local'].quantile(0.75),
            'mean_increase_pct': ((df['price_bid_local'] / df['price_start_local'] - 1) * 100).mean()
        }
        
        print(f"🎯 Выполнено заказов: {df['is_done'].sum()} из {len(df)} ({df['is_done'].mean():.1%})")
        print(f"💰 Статистика цен: {self.price_stats['min_price']:.0f}-{self.price_stats['max_price']:.0f} руб")
        print(f"📈 Среднее увеличение цены: {self.price_stats['mean_increase_pct']:.1f}%")
        
        self._perform_data_analysis(df)
        
        return df
    
    def _perform_data_analysis(self, df):
        print("\n📊 Глубокий анализ данных...")
        
        # Корреляция
        corr = df[Config.FEATURE_COLUMNS + ['is_done']].corr()
        plt.figure(figsize=(12, 10))
        sns.heatmap(corr, annot=True, cmap='coolwarm', fmt='.2f')
        plt.title('Корреляционная матрица')
        plt.savefig(os.path.join(Config.VISUALIZATION_DIR, 'correlation_heatmap.png'))
        plt.close()
        
        # Зависимость от времени суток
        hourly_acceptance = df.groupby('hour')['is_done'].mean()
        plt.figure(figsize=(10, 6))
        hourly_acceptance.plot(kind='bar')
        plt.title('Вероятность принятия по часам')
        plt.ylabel('Вероятность')
        plt.savefig(os.path.join(Config.VISUALIZATION_DIR, 'hourly_acceptance.png'))
        plt.close()
        
        # Зависимость от дня недели
        weekly_acceptance = df.groupby('day_of_week')['is_done'].mean()
        plt.figure(figsize=(10, 6))
        weekly_acceptance.plot(kind='bar')
        plt.title('Вероятность принятия по дням недели')
        plt.ylabel('Вероятность')
        plt.savefig(os.path.join(Config.VISUALIZATION_DIR, 'weekly_acceptance.png'))
        plt.close()
        
        # Распределение увеличения цены
        df['price_increase_pct'] = (df['price_bid_local'] / df['price_start_local'] - 1) * 100
        accepted_increase = df[df['is_done'] == 1]['price_increase_pct']
        plt.figure(figsize=(10, 6))
        sns.histplot(accepted_increase, kde=True)
        plt.title('Распределение увеличения цены для принятых заказов')
        plt.xlabel('Увеличение цены (%)')
        plt.savefig(os.path.join(Config.VISUALIZATION_DIR, 'price_increase_distribution.png'))
        plt.close()
        
        print(f"📈 Визуализации сохранены в: {Config.VISUALIZATION_DIR}")
        print(f"🔑 Ключевые insights:")
        print(f"   - Корреляция цены и принятия: {corr['is_done']['price_bid_local']:.2f}")
        print(f"   - Максимальная вероятность в час: {hourly_acceptance.idxmax()} ({hourly_acceptance.max():.1%})")
        print(f"   - Среднее увеличение для принятых: {accepted_increase.mean():.1f}%")
    
    def prepare_order_features(self, order_data):
        features = {
            'distance_in_meters': order_data.get('distance_in_meters', 0),
            'duration_in_seconds': order_data.get('duration_in_seconds', 0),
            'pickup_in_meters': order_data.get('pickup_in_meters', 0),
            'pickup_in_seconds': order_data.get('pickup_in_seconds', 0),
            'price_start_local': order_data.get('price_start_local', 0),
            'price_bid_local': order_data.get('price_bid_local', order_data.get('price_start_local', 0)),
            'driver_rating': order_data.get('driver_rating', 5.0),
        }
        
        order_time = pd.to_datetime(order_data.get('order_timestamp', pd.Timestamp.now()))
        features['hour'] = order_time.hour
        features['day_of_week'] = order_time.dayofweek
        features['month'] = order_time.month
        
        # Дополнительные фичи
        features['price_ratio'] = features['price_bid_local'] / features['price_start_local'] if features['price_start_local'] > 0 else 1
        features['distance_per_minute'] = features['distance_in_meters'] / (features['duration_in_seconds'] / 60) if features['duration_in_seconds'] > 0 else 0
        features['pickup_time_ratio'] = features['pickup_in_seconds'] / features['duration_in_seconds'] if features['duration_in_seconds'] > 0 else 0
        
        for col in Config.CATEGORICAL_COLUMNS:
            value = order_data.get(col, 'unknown')
            encoder_key = f'{col}_encoded'
            if col in self.label_encoders:
                try:
                    classes = list(self.label_encoders[col].classes_)
                    if value in classes:
                        features[encoder_key] = classes.index(value)
                    else:
                        features[encoder_key] = 0
                except:
                    features[encoder_key] = 0
            else:
                features[encoder_key] = 0
        
        return features
    
    def scale_features(self, X, fit=False):
        """Масштабирование признаков для нейронной сети"""
        if fit:
            X_scaled = self.scaler.fit_transform(X)
            self.is_scaler_fitted = True
        else:
            if not self.is_scaler_fitted:
                raise ValueError("Scaler не был обучен! Сначала вызовите scale_features с fit=True")
            X_scaled = self.scaler.transform(X)
        return X_scaled

# Нейронная сеть модель
class NeuralNetworkModel:
    def __init__(self, input_dim):
        self.model = None
        self.input_dim = input_dim
        self.history = None

    def build_model(self, hidden_layers=Config.NN_HIDDEN_LAYERS, dropout_rate=Config.NN_DROPOUT_RATE):
        """Построение архитектуры нейронной сети"""
        model = Sequential()
        
        # Входной слой
        model.add(Dense(hidden_layers[0], input_dim=self.input_dim, activation='relu', 
                       kernel_regularizer=l2(0.001)))
        model.add(BatchNormalization())
        model.add(Dropout(dropout_rate))
        
        # Скрытые слои
        for units in hidden_layers[1:]:
            model.add(Dense(units, activation='relu', kernel_regularizer=l2(0.001)))
            model.add(BatchNormalization())
            model.add(Dropout(dropout_rate))
        
        # Выходной слой
        model.add(Dense(1, activation='sigmoid'))
        
        # Компиляция модели
        optimizer = Adam(learning_rate=Config.NN_LEARNING_RATE)
        model.compile(optimizer=optimizer, 
                     loss='binary_crossentropy', 
                     metrics=['accuracy', 'AUC'])
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=Config.NN_EPOCHS, batch_size=Config.NN_BATCH_SIZE):
        """Обучение нейронной сети"""
        if self.model is None:
            self.build_model()
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7),
            ModelCheckpoint(Config.MODEL_PATH, monitor='val_auc', save_best_only=True, mode='max')
        ]
        
        # Обучение
        self.history = self.model.fit(
            X_train, y_train,
            validation_data=(X_val, y_val),
            epochs=epochs,
            batch_size=batch_size,
            callbacks=callbacks,
            verbose=1
        )
        
        return self.history
    
    def predict_proba(self, X):
        """Предсказание вероятностей"""
        if self.model is None:
            raise ValueError("Модель не обучена!")
        return self.model.predict(X, verbose=0).flatten()
    
    def plot_training_history(self):
        """Визуализация процесса обучения"""
        if self.history is None:
            print("Нет истории обучения для визуализации")
            return
        
        fig, axes = plt.subplots(1, 3, figsize=(15, 5))
        
        # Loss
        axes[0].plot(self.history.history['loss'], label='Training Loss')
        axes[0].plot(self.history.history['val_loss'], label='Validation Loss')
        axes[0].set_title('Model Loss')
        axes[0].set_xlabel('Epoch')
        axes[0].set_ylabel('Loss')
        axes[0].legend()
        
        # Accuracy
        axes[1].plot(self.history.history['accuracy'], label='Training Accuracy')
        axes[1].plot(self.history.history['val_accuracy'], label='Validation Accuracy')
        axes[1].set_title('Model Accuracy')
        axes[1].set_xlabel('Epoch')
        axes[1].set_ylabel('Accuracy')
        axes[1].legend()
        
        # AUC - используем правильные ключи
        auc_key = 'auc' if 'auc' in self.history.history else 'val_auc'
        val_auc_key = 'val_auc' if 'val_auc' in self.history.history else 'val_auc'
        
        if auc_key in self.history.history:
            axes[2].plot(self.history.history[auc_key], label='Training AUC')
            if val_auc_key in self.history.history:
                axes[2].plot(self.history.history[val_auc_key], label='Validation AUC')
            axes[2].set_title('Model AUC')
            axes[2].set_xlabel('Epoch')
            axes[2].set_ylabel('AUC')
            axes[2].legend()
        else:
            # Если AUC нет, показываем точность еще раз или другую метрику
            axes[2].plot(self.history.history['accuracy'], label='Training Accuracy', alpha=0.5)
            axes[2].plot(self.history.history['val_accuracy'], label='Validation Accuracy', alpha=0.5)
            axes[2].set_title('Model Accuracy (Detailed)')
            axes[2].set_xlabel('Epoch')
            axes[2].set_ylabel('Accuracy')
            axes[2].legend()
        
        plt.tight_layout()
        plt.savefig(os.path.join(Config.VISUALIZATION_DIR, 'training_history.png'))
        plt.close()
        print("📊 График обучения сохранен")

# Основной оптимизатор цен
class PriceOptimizer:
    def __init__(self, model_path=Config.MODEL_PATH):
        self.model = None
        self.data_processor = DataProcessor()
        self.model_path = model_path
        self.feature_importances = None
    
    def fit(self, df, incremental_learning=False):
        print("🔄 Подготовка данных для нейронной сети...")
        df_processed = self.data_processor.prepare_features(df)
        
        if df_processed is None:
            print("❌ Не удалось подготовить данные")
            return False
        
        initial_size = len(df_processed)
        df_processed = df_processed.dropna(subset=Config.FEATURE_COLUMNS + ['is_done'])
        final_size = len(df_processed)
        
        print(f"📉 Удалено строк с пропусками: {initial_size - final_size}")
        
        if final_size == 0:
            print("❌ Нет данных для обучения после очистки")
            return False
        
        X = df_processed[Config.FEATURE_COLUMNS]
        y = df_processed['is_done']
        
        print(f"🎯 Размерность данных для обучения: {X.shape}")
        print(f"⚖️ Баланс классов: {y.mean():.1%} положительных")
        
        if Config.USE_SMOTE:
            print("🔄 Применение SMOTE для баланса классов...")
            smote = SMOTE(random_state=42)
            X, y = smote.fit_resample(X, y)
            print(f"   Новый баланс: {y.mean():.1%}")
        
        X_train, X_val, y_train, y_val = train_test_split(
            X, y, test_size=0.2, random_state=42, stratify=y
        )
        
        # Масштабирование признаков
        X_train_scaled = self.data_processor.scale_features(X_train, fit=True)
        X_val_scaled = self.data_processor.scale_features(X_val, fit=False)
        
        if incremental_learning and self.model is not None:
            print("🔄 Дообучение существующей нейронной сети...")
            # Для дообучения загружаем модель и продолжаем обучение
            self.model.train(X_train_scaled, y_train, X_val_scaled, y_val, epochs=500)
        else:
            print("🤖 Обучение нейронной сети...")
            self.model = NeuralNetworkModel(input_dim=X_train_scaled.shape[1])
            self.model.build_model()
            
            print("📊 Архитектура нейронной сети:")
            self.model.model.summary()
            
            # Обучение модели
            history = self.model.train(X_train_scaled, y_train, X_val_scaled, y_val)
            
            # Визуализация обучения
            self.model.plot_training_history()
        
        # Оценка модели
        y_pred_proba = self.model.predict_proba(X_val_scaled)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        print(f"📊 ROC-AUC: {roc_auc:.4f}")
        
        y_pred = (y_pred_proba > 0.5).astype(int)
        print("\n📈 Отчет классификации:")
        print(classification_report(y_val, y_pred))
        
        # Анализ важности признаков (через permutation importance)
        self._calculate_feature_importance(X_val_scaled, y_val, Config.FEATURE_COLUMNS)
        
        self.save_model()
        return True
    
    def _calculate_feature_importance(self, X_val, y_val, feature_names, n_repeats=5):
        """Вычисление важности признаков через permutation importance"""
        print("\n🔑 Вычисление важности признаков...")
        
        baseline_score = roc_auc_score(y_val, self.model.predict_proba(X_val))
        importances = np.zeros(len(feature_names))
        
        for i, feature_idx in enumerate(range(len(feature_names))):
            scores = []
            for _ in range(n_repeats):
                X_permuted = X_val.copy()
                np.random.shuffle(X_permuted[:, feature_idx])
                permuted_score = roc_auc_score(y_val, self.model.predict_proba(X_permuted))
                scores.append(baseline_score - permuted_score)
            
            importances[i] = np.mean(scores)
        
        # Нормализация важностей
        if importances.sum() > 0:
            importances = importances / importances.sum()
        
        self.feature_importances = dict(zip(feature_names, importances))
        self._print_feature_importances()
    
    def _print_feature_importances(self):
        print("\n🔑 Важность признаков (Permutation Importance):")
        sorted_importances = sorted(
            self.feature_importances.items(),
            key=lambda x: x[1],
            reverse=True
        )
        for feature, importance in sorted_importances[:10]:
            print(f"   {feature}: {importance:.4f}")
    
    def save_model(self):
        try:
            # Сохраняем нейронную сеть
            if self.model and self.model.model:
                self.model.model.save(self.model_path)
            
            # Сохраняем остальные компоненты
            processor_data = {
                'label_encoders': self.data_processor.label_encoders,
                'price_stats': self.data_processor.price_stats,
                'feature_importances': self.feature_importances,
                'timestamp': datetime.now()
            }
            
            with open(Config.SCALER_PATH, 'wb') as f:
                pickle.dump({
                    'scaler': self.data_processor.scaler,
                    'is_scaler_fitted': self.data_processor.is_scaler_fitted,
                    'processor_data': processor_data
                }, f)
            
            print(f"💾 Модель сохранена в: {self.model_path}")
            print(f"💾 Scaler сохранен в: {Config.SCALER_PATH}")
        except Exception as e:
            print(f"❌ Ошибка сохранения модели: {e}")
    
    def load_model(self):
        try:
            if not os.path.exists(self.model_path) or not os.path.exists(Config.SCALER_PATH):
                print(f"❌ Файлы модели не найдены: {self.model_path} или {Config.SCALER_PATH}")
                return False
            
            # Загружаем нейронную сеть
            self.model = NeuralNetworkModel(input_dim=len(Config.FEATURE_COLUMNS))
            self.model.model = load_model(self.model_path)
            
            # Загружаем scaler и данные процессора
            with open(Config.SCALER_PATH, 'rb') as f:
                saved_data = pickle.load(f)
            
            self.data_processor.scaler = saved_data['scaler']
            self.data_processor.is_scaler_fitted = saved_data['is_scaler_fitted']
            self.data_processor.label_encoders = saved_data['processor_data']['label_encoders']
            self.data_processor.price_stats = saved_data['processor_data'].get('price_stats', {})
            self.feature_importances = saved_data['processor_data'].get('feature_importances', {})
            
            print(f"📂 Модель загружена из: {self.model_path}")
            print(f"🕒 Модель обучена: {saved_data['processor_data']['timestamp']}")
            self._print_feature_importances()
            return True
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            return False
    
    def predict_probability(self, order_features, bid_price):
        if self.model is None:
            raise ValueError("Модель не обучена!")
        
        feature_dict = order_features.copy()
        feature_dict['price_bid_local'] = bid_price
        feature_dict['price_ratio'] = bid_price / feature_dict['price_start_local'] if feature_dict['price_start_local'] > 0 else 1
        
        feature_df = pd.DataFrame([feature_dict])[Config.FEATURE_COLUMNS]
        
        # Масштабирование признаков
        feature_scaled = self.data_processor.scale_features(feature_df)
        
        probability = self.model.predict_proba(feature_scaled)[0]
        return max(0.0, min(1.0, probability))

# Калькулятор цен с тремя вариантами рекомендаций
class CalculatorService:
    def __init__(self, price_optimizer):
        self.price_optimizer = price_optimizer
    
    def calculate_optimal_price(self, order_features, show_diagnostics=True):
        current_price = order_features.get('price_bid_local', order_features.get('price_start_local', 0))
        current_prob = self.price_optimizer.predict_probability(order_features, current_price)
        current_income = current_prob * current_price
        
        if show_diagnostics:
            self._print_current_state(current_price, current_prob, current_income)
        
        price_range = self._get_price_range_from_data(current_price)
        
        if show_diagnostics:
            self._print_price_analysis(order_features, price_range, current_price)
        
        # Находим три варианта цен
        result = self._find_three_price_strategies(order_features, price_range, current_price, show_diagnostics)
        
        if show_diagnostics:
            self._print_final_recommendation(result, current_income, current_prob)
        
        return result
    
    def _get_price_range_from_data(self, current_price):
        if self.price_optimizer.data_processor.price_stats:
            min_price = max(50, self.price_optimizer.data_processor.price_stats.get('min_price', 50))
            max_price = min(2000, self.price_optimizer.data_processor.price_stats.get('max_price', 1000))
            return (min_price, max_price)
        else:
            return (max(50, current_price * 0.5), min(1000, current_price * 2.0))
    
    def _find_three_price_strategies(self, order_features, price_range, current_price, show_diagnostics):
        min_price, max_price = price_range
        current_prob = self.price_optimizer.predict_probability(order_features, current_price)
        current_income = current_prob * current_price
        
        # Генерация тестовых цен
        test_prices = np.unique(np.logspace(np.log10(min_price), np.log10(max_price), num=50, dtype=int))
        test_prices = np.append(test_prices, current_price)
        test_prices = np.sort(np.unique(test_prices))
        
        # Собираем данные по всем ценам
        price_data = []
        for price in test_prices:
            prob = self.price_optimizer.predict_probability(order_features, price)
            income = prob * price
            price_data.append({
                'price': price,
                'probability': prob,
                'income': income
            })
        
        # Сортируем по доходу для нахождения оптимальной цены
        price_data_sorted_by_income = sorted(price_data, key=lambda x: x['income'], reverse=True)
        
        # 1. ТОЧНЫЙ вариант (максимальная вероятность)
        precise_data = max(price_data, key=lambda x: x['probability'])
        
        # 2. УМЕРЕННЫЙ вариант (баланс вероятности и дохода)
        # Ищем цены с вероятностью не менее 70% от максимальной и берем ту, у которой максимальный доход
        min_prob_for_moderate = precise_data['probability'] * 0.7
        moderate_candidates = [p for p in price_data if p['probability'] >= min_prob_for_moderate]
        if moderate_candidates:
            moderate_data = max(moderate_candidates, key=lambda x: x['income'])
        else:
            moderate_data = price_data_sorted_by_income[1] if len(price_data_sorted_by_income) > 1 else price_data_sorted_by_income[0]
        
        # 3. РИСКОВАННЫЙ вариант (высокий доход, но вероятность < 50%)
        # Ищем цены с вероятностью < 50% и максимальным доходом
        risky_candidates = [p for p in price_data if p['probability'] < 0.5]
        if risky_candidates:
            risky_data = max(risky_candidates, key=lambda x: x['income'])
        else:
            # Если нет цен с вероятностью < 50%, берем самую высокую цену с разумной вероятностью
            risky_candidates = [p for p in price_data if p['probability'] > 0.3]
            if risky_candidates:
                risky_data = max(risky_candidates, key=lambda x: x['price'])
            else:
                risky_data = price_data_sorted_by_income[0]
        
        if show_diagnostics:
            print(f"\n📊 АНАЛИЗ ТРЕХ СТРАТЕГИЙ:")
            print("=" * 70)
            print(f"   {'Тип':<12} | {'Цена':>6} | {'Вероятность':>12} | {'Ожидаемый доход':>8}")
            print(f"   {'-'*12} | {'-'*6} | {'-'*12} | {'-'*8}")
            
            strategies = [
                ("ТОЧНЫЙ", precise_data),
                ("УМЕРЕННЫЙ", moderate_data), 
                ("РИСКОВАННЫЙ", risky_data)
            ]
            
            for name, data in strategies:
                print(f"   {name:<12} | {data['price']:6.0f} | {data['probability']:>11.1%} | {data['income']:>8.1f}")
        
        current_income = self.price_optimizer.predict_probability(order_features, current_price) * current_price
        
        return {
            'precise': {
                'price': round(precise_data['price']),
                'probability': round(precise_data['probability'], 3),
                'income': round(precise_data['income'], 2),
                'description': 'Наибольшая вероятность выполнения заказа'
            },
            'moderate': {
                'price': round(moderate_data['price']),
                'probability': round(moderate_data['probability'], 3),
                'income': round(moderate_data['income'], 2),
                'description': 'Оптимальный баланс цены и вероятности'
            },
            'risky': {
                'price': round(risky_data['price']),
                'probability': round(risky_data['probability'], 3),
                'income': round(risky_data['income'], 2),
                'description': 'Высокий доход при умеренном риске'
            },
            'current': {
                'price': round(current_price),
                'probability': round(current_prob, 3),
                'income': round(current_income, 2)
            }
        }
    
    def _print_current_state(self, current_price, current_prob, current_income):
        print(f"\n🔍 ТЕКУЩАЯ СИТУАЦИЯ")
        print("=" * 60)
        print(f"💰 Текущая цена: {current_price:.0f} руб")
        print(f"📈 Вероятность принятия: {current_prob:.1%}")
        print(f"💵 Ожидаемый доход: {current_income:.2f} руб")
    
    def _print_price_analysis(self, order_features, price_range, current_price):
        min_price, max_price = price_range
        
        print(f"\n📊 ДИАПАЗОН АНАЛИЗА:")
        print(f"   Минимальная цена: {min_price:.0f} руб")
        print(f"   Максимальная цена: {max_price:.0f} руб")
        print(f"   Текущая цена: {current_price:.0f} руб")
        
        if self.price_optimizer.data_processor.price_stats:
            stats = self.price_optimizer.data_processor.price_stats
            print(f"\n📈 ИСТОРИЧЕСКАЯ СТАТИСТИКА:")
            print(f"   Средняя цена: {stats.get('mean_price', 0):.0f} руб")
            print(f"   Диапазон: {stats.get('min_price', 0):.0f}-{stats.get('max_price', 0):.0f} руб")
            print(f"   Среднее увеличение: {stats.get('mean_increase_pct', 0):.1f}%")
    
    def _print_final_recommendation(self, result, current_income, current_prob):
        print(f"\n✅ РЕКОМЕНДАЦИИ ML МОДЕЛИ:")
        print("=" * 70)
        
        strategies = [
            ("🎯 ТОЧНЫЙ", result['precise']),
            ("⚖️  УМЕРЕННЫЙ", result['moderate']),
            ("🎲 РИСКОВАННЫЙ", result['risky'])
        ]
        
        for emoji_name, strategy in strategies:
            price_diff = strategy['price'] - result['current']['price']
            income_diff = strategy['income'] - current_income
            prob_diff = strategy['probability'] - current_prob
            
            print(f"\n{emoji_name}:")
            print(f"   💰 Цена: {strategy['price']} руб ({price_diff:+.0f} руб)")
            print(f"   📈 Вероятность: {strategy['probability']:.1%} ({prob_diff:+.1%})")
            print(f"   💵 Ожидаемый доход: {strategy['income']:.2f} руб ({income_diff:+.2f} руб)")
            print(f"   📝 {strategy['description']}")
        
        print(f"\n⚡ СРАВНЕНИЕ С ТЕКУЩЕЙ ЦЕНОЙ ({result['current']['price']} руб):")
        best_strategy = max([result['precise'], result['moderate'], result['risky']], 
                           key=lambda x: x['income'])
        
        if best_strategy['income'] > current_income:
            improvement_pct = (best_strategy['income'] - current_income) / current_income * 100
            print(f"   🎉 Лучшая стратегия увеличивает доход на {improvement_pct:.1f}%")
        else:
            print("   💡 Текущая цена уже оптимальна")

# Главное приложение
class TaxiPriceOptimizerApp:
    def __init__(self):
        self.price_optimizer = PriceOptimizer()
        self.calculator_service = CalculatorService(self.price_optimizer)
        self.data = None
    
    def load_data(self):
        try:
            self.data = pd.read_csv(Config.DATA_PATH)
            print(f"✅ Данные загружены: {self.data.shape} строк")
            return True
        except Exception as e:
            print(f"❌ Ошибка загрузки данных: {e}")
            return False
    
    def interactive_calculator(self):
        print("\n" + "="*60)
        print("🧮 КАЛЬКУЛЯТОР ОПТИМАЛЬНОЙ ЦЕНЫ")
        print("="*60)
        
        if self.price_optimizer.model is None:
            print("❌ Модель не загружена! Сначала обучите или загрузите модель.")
            return
        
        print("\n📝 Введите параметры заказа:")
        
        try:
            order_features = self._get_order_input()
            print("\n💰 Расчет оптимальной цены...")
            
            result = self.calculator_service.calculate_optimal_price(order_features, show_diagnostics=True)
            
            print("\n" + "="*70)
            print("✅ РЕЗУЛЬТАТЫ АНАЛИЗА!")
            print("="*70)
            
            # Показываем итоговую таблицу для сравнения
            print(f"\n📊 СВОДНАЯ ТАБЛИЦА:")
            print("-" * 70)
            print(f"{'СТРАТЕГИЯ':<15} | {'ЦЕНА':>8} | {'ВЕРОЯТНОСТЬ':>12} | {'ДОХОД':>10}")
            print(f"{'-'*15} | {'-'*8} | {'-'*12} | {'-'*10}")
            
            strategies = [
                ("ТЕКУЩАЯ", result['current']),
                ("ТОЧНЫЙ", result['precise']),
                ("УМЕРЕННЫЙ", result['moderate']),
                ("РИСКОВАННЫЙ", result['risky'])
            ]
            
            for name, data in strategies:
                if name == "ТЕКУЩАЯ":
                    print(f"{name:<15} | {data['price']:>8} | {data['probability']:>11.1%} | {data['income']:>10.2f}")
                else:
                    price_diff = data['price'] - result['current']['price']
                    income_diff = data['income'] - result['current']['income']
                    print(f"{name:<15} | {data['price']:>8} | {data['probability']:>11.1%} | {data['income']:>10.2f}")
            
        except Exception as e:
            print(f"❌ Ошибка: {e}")
    
    def _get_order_input(self):
        order_features = {}
        
        print("\n📏 Основные параметры:")
        order_features['distance_in_meters'] = float(input("Расстояние (метры): ") or 1000)
        order_features['duration_in_seconds'] = float(input("Длительность поездки (секунды): ") or 600)
        order_features['pickup_in_meters'] = float(input("Расстояние до подачи (метры): ") or 500)
        order_features['pickup_in_seconds'] = float(input("Время до подачи (секунды): ") or 300)
        
        print("\n💰 ПАРАМЕТРЫ ЦЕНЫ:")
        order_features['price_start_local'] = float(input("Начальная цена (руб): ") or 100)
        current_price = float(input("Текущая рассматриваемая цена (руб): ") or order_features['price_start_local'])
        order_features['price_bid_local'] = current_price
        
        order_features['driver_rating'] = float(input("Рейтинг водителя (0-5): ") or 4.5)
        
        print("\n🕒 Временные параметры (оставьте пустыми для текущего времени):")
        hour = input("Час (0-23): ")
        order_features['hour'] = int(hour) if hour else datetime.now().hour
        
        day_of_week = input("День недели (0-6, где 0-понедельник): ")
        order_features['day_of_week'] = int(day_of_week) if day_of_week else datetime.now().weekday()
        
        month = input("Месяц (1-12): ")
        order_features['month'] = int(month) if month else datetime.now().month
        
        print("\n🚗 Параметры автомобиля и платформы:")
        carname = input("Марка автомобиля: ") or 'unknown'
        carmodel = input("Модель автомобиля: ") or 'unknown'
        platform = input("Платформа: ") or 'unknown'
        
        order_features['carname'] = carname
        order_features['carmodel'] = carmodel
        order_features['platform'] = platform
        
        # Кодирование переносится в prepare_order_features
        return self.price_optimizer.data_processor.prepare_order_features(order_features)
    
    def run(self):
        print("🚗 КАЛЬКУЛЯТОР ОПТИМАЛЬНОЙ ЦЕНЫ ДЛЯ ТАКСИ (НЕЙРОННАЯ СЕТЬ)")
        print("="*50)
        print("🎯 Находит 'золотую середину' между")
        print("   вероятностью принятия заказа и заработком водителя")
        print("="*50)
        
        self.load_data()
        
        while True:
            print("\n" + "="*50)
            print("📋 ГЛАВНОЕ МЕНЮ")
            print("="*50)
            print("1. 🧮 Калькулятор оптимальной цены")
            print("2. 🤖 Обучение новой нейронной сети")
            print("3. 📂 Загрузить сохраненную модель")
            print("4. 🔄 Дообучить модель")
            print("5. 🚪 Выход")
            
            choice = input("\nВыберите действие (1-5): ").strip()
            
            if choice == '1':
                self.interactive_calculator()
            elif choice == '2':
                self._handle_training(incremental=False)
            elif choice == '3':
                self._handle_model_loading()
            elif choice == '4':
                self._handle_training(incremental=True)
            elif choice == '5':
                print("👋 До свидания!")
                break
            else:
                print("❌ Неверный выбор! Попробуйте снова.")
    
    def _handle_training(self, incremental):
        if self.data is not None:
            print(f"🔄 {'Дообучение' if incremental else 'Обучение новой'} нейронной сети...")
            success = self.price_optimizer.fit(self.data, incremental_learning=incremental)
            if success:
                print("✅ Нейронная сеть успешно обучена!")
        else:
            print("❌ Нет данных для обучения!")
    
    def _handle_model_loading(self):
        if self.price_optimizer.load_model():
            print("✅ Модель успешно загружена!")
        else:
            print("❌ Не удалось загрузить модель!")

if __name__ == "__main__":
    app = TaxiPriceOptimizerApp()
    app.run()