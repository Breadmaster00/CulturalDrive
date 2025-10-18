# main.py
import numpy as np
import pandas as pd
import tensorflow as tf
from keras.models import Sequential, load_model
from keras.layers import Dense, Dropout, BatchNormalization
from keras.optimizers import Adam
from keras.callbacks import EarlyStopping, ReduceLROnPlateau, ModelCheckpoint
from keras.regularizers import l2
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import LabelEncoder, StandardScaler
from sklearn.metrics import roc_auc_score, classification_report
from imblearn.over_sampling import SMOTE
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
from typing import Dict, Optional, List, Any
import pickle
import os
from datetime import datetime
from fastapi.responses import HTMLResponse
import warnings
warnings.filterwarnings('ignore')

# Конфигурация для калькулятора
class CalculatorConfig:
    MODEL_PATH = 'price_optimizer_nn_model.h5'
    SCALER_PATH = 'scaler.pkl'
    DATA_PATH = 'train.csv'
    FEATURE_COLUMNS = [
        'distance_in_meters', 'duration_in_seconds', 'pickup_in_meters', 'pickup_in_seconds',
        'price_start_local', 'price_bid_local', 'driver_rating',
        'hour', 'day_of_week', 'month', 'carname_encoded', 'carmodel_encoded', 'platform_encoded',
        'price_ratio', 'distance_per_minute', 'pickup_time_ratio'
    ]
    CATEGORICAL_COLUMNS = ['carname', 'carmodel', 'platform']
    REQUIRED_COLUMNS = [
        'order_timestamp', 'distance_in_meters', 'duration_in_seconds', 
        'pickup_in_meters', 'pickup_in_seconds', 'price_start_local', 
        'price_bid_local', 'driver_rating', 'carname', 'carmodel', 
        'platform', 'is_done'
    ]

# Pydantic модели для API
class OrderData(BaseModel):
    distance_in_meters: float
    duration_in_seconds: float
    pickup_in_meters: float
    pickup_in_seconds: float
    price_start_local: float
    driver_rating: float = 5.0
    carname: str = "unknown"
    carmodel: str = "unknown"
    platform: str = "unknown"
    order_timestamp: Optional[str] = None
    current_price: Optional[float] = None

class OptimizationResponse(BaseModel):
    success: bool
    strategies: Dict[str, Any]
    message: Optional[str] = None

class TrainingResponse(BaseModel):
    success: bool
    message: str
    metrics: Optional[Dict[str, Any]] = None

# Обработчик данных
class DataProcessor:
    def __init__(self):
        self.label_encoders = {}
        self.price_stats = {}
        self.scaler = StandardScaler()
        self.is_scaler_fitted = False
    
    def prepare_features(self, df):
        df = df.copy()
        
        print("🔍 Анализ данных из CSV...")
        print(f"Исходный размер данных: {df.shape}")
        
        missing_columns = [col for col in CalculatorConfig.REQUIRED_COLUMNS if col not in df.columns]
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
        
        for col in CalculatorConfig.CATEGORICAL_COLUMNS:
            if col not in self.label_encoders:
                self.label_encoders[col] = LabelEncoder()
                df[col] = df[col].fillna('unknown')
                self.label_encoders[col].fit(df[col])
            
            df[f'{col}_encoded'] = self.label_encoders[col].transform(df[col])
        
        df['is_done'] = df['is_done'].map({'done': 1, 'cancel': 0})
        
        self.price_stats = {
            'min_price': float(df['price_bid_local'].min()),
            'max_price': float(df['price_bid_local'].max()),
            'mean_price': float(df['price_bid_local'].mean()),
            'std_price': float(df['price_bid_local'].std()),
            'q25': float(df['price_bid_local'].quantile(0.25)),
            'q75': float(df['price_bid_local'].quantile(0.75)),
            'mean_increase_pct': float(((df['price_bid_local'] / df['price_start_local'] - 1) * 100).mean())
        }
        
        print(f"🎯 Выполнено заказов: {df['is_done'].sum()} из {len(df)} ({df['is_done'].mean():.1%})")
        print(f"💰 Статистика цен: {self.price_stats['min_price']:.0f}-{self.price_stats['max_price']:.0f} руб")
        print(f"📈 Среднее увеличение цены: {self.price_stats['mean_increase_pct']:.1f}%")
        
        return df
    
    def prepare_order_features(self, order_data):
        features = {
            'distance_in_meters': float(order_data.get('distance_in_meters', 0)),
            'duration_in_seconds': float(order_data.get('duration_in_seconds', 0)),
            'pickup_in_meters': float(order_data.get('pickup_in_meters', 0)),
            'pickup_in_seconds': float(order_data.get('pickup_in_seconds', 0)),
            'price_start_local': float(order_data.get('price_start_local', 0)),
            'price_bid_local': float(order_data.get('price_bid_local', order_data.get('price_start_local', 0))),
            'driver_rating': float(order_data.get('driver_rating', 5.0)),
        }
        
        order_time = pd.to_datetime(order_data.get('order_timestamp', pd.Timestamp.now()))
        features['hour'] = int(order_time.hour)
        features['day_of_week'] = int(order_time.dayofweek)
        features['month'] = int(order_time.month)
        
        # Дополнительные фичи
        features['price_ratio'] = float(features['price_bid_local'] / features['price_start_local'] if features['price_start_local'] > 0 else 1)
        features['distance_per_minute'] = float(features['distance_in_meters'] / (features['duration_in_seconds'] / 60) if features['duration_in_seconds'] > 0 else 0)
        features['pickup_time_ratio'] = float(features['pickup_in_seconds'] / features['duration_in_seconds'] if features['duration_in_seconds'] > 0 else 0)
        
        for col in CalculatorConfig.CATEGORICAL_COLUMNS:
            value = order_data.get(col, 'unknown')
            encoder_key = f'{col}_encoded'
            if col in self.label_encoders:
                try:
                    classes = list(self.label_encoders[col].classes_)
                    if value in classes:
                        features[encoder_key] = int(classes.index(value))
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

    def build_model(self):
        """Построение архитектуры нейронной сети"""
        model = Sequential()
        
        # Входной слой
        model.add(Dense(512, input_dim=self.input_dim, activation='relu', 
                       kernel_regularizer=l2(0.001)))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))
        
        # Скрытые слои
        model.add(Dense(256, activation='relu', kernel_regularizer=l2(0.001)))
        model.add(BatchNormalization())
        model.add(Dropout(0.3))
        
        model.add(Dense(128, activation='relu', kernel_regularizer=l2(0.001)))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        
        model.add(Dense(64, activation='relu', kernel_regularizer=l2(0.001)))
        model.add(BatchNormalization())
        model.add(Dropout(0.2))
        
        # Выходной слой
        model.add(Dense(1, activation='sigmoid'))
        
        # Компиляция модели
        optimizer = Adam(learning_rate=0.001)
        model.compile(optimizer=optimizer, 
                     loss='binary_crossentropy', 
                     metrics=['accuracy', 'AUC'])
        
        self.model = model
        return model
    
    def train(self, X_train, y_train, X_val, y_val, epochs=100, batch_size=256):
        """Обучение нейронной сети"""
        if self.model is None:
            self.build_model()
        
        # Callbacks
        callbacks = [
            EarlyStopping(monitor='val_loss', patience=15, restore_best_weights=True),
            ReduceLROnPlateau(monitor='val_loss', factor=0.5, patience=10, min_lr=1e-7),
            ModelCheckpoint(CalculatorConfig.MODEL_PATH, monitor='val_auc', save_best_only=True, mode='max')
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
        predictions = self.model.predict(X, verbose=0).flatten()
        # Преобразуем numpy array в Python list
        return [float(x) for x in predictions]

# Основной оптимизатор цен
class PriceOptimizer:
    def __init__(self):
        self.model = None
        self.data_processor = DataProcessor()
    
    def fit(self, df):
        print("🔄 Подготовка данных для нейронной сети...")
        df_processed = self.data_processor.prepare_features(df)
        
        if df_processed is None:
            print("❌ Не удалось подготовить данные")
            return False, None
        
        initial_size = len(df_processed)
        df_processed = df_processed.dropna(subset=CalculatorConfig.FEATURE_COLUMNS + ['is_done'])
        final_size = len(df_processed)
        
        print(f"📉 Удалено строк с пропусками: {initial_size - final_size}")
        
        if final_size == 0:
            print("❌ Нет данных для обучения после очистки")
            return False, None
        
        X = df_processed[CalculatorConfig.FEATURE_COLUMNS]
        y = df_processed['is_done']
        
        print(f"🎯 Размерность данных для обучения: {X.shape}")
        print(f"⚖️ Баланс классов: {y.mean():.1%} положительных")
        
        # Применение SMOTE для баланса классов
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
        
        print("🤖 Обучение нейронной сети...")
        self.model = NeuralNetworkModel(input_dim=X_train_scaled.shape[1])
        self.model.build_model()
        
        # Обучение модели
        history = self.model.train(X_train_scaled, y_train, X_val_scaled, y_val)
        
        # Оценка модели
        y_pred_proba = self.model.predict_proba(X_val_scaled)
        roc_auc = roc_auc_score(y_val, y_pred_proba)
        print(f"📊 ROC-AUC: {roc_auc:.4f}")
        
        y_pred = (np.array(y_pred_proba) > 0.5).astype(int)
        print("\n📈 Отчет классификации:")
        print(classification_report(y_val, y_pred))
        
        self.save_model()
        return True, {"roc_auc": float(roc_auc)}
    
    def save_model(self):
        try:
            # Сохраняем нейронную сеть
            if self.model and self.model.model:
                self.model.model.save(CalculatorConfig.MODEL_PATH)
            
            # Сохраняем остальные компоненты
            processor_data = {
                'label_encoders': self.data_processor.label_encoders,
                'price_stats': self.data_processor.price_stats,
                'timestamp': datetime.now()
            }
            
            with open(CalculatorConfig.SCALER_PATH, 'wb') as f:
                pickle.dump({
                    'scaler': self.data_processor.scaler,
                    'is_scaler_fitted': self.data_processor.is_scaler_fitted,
                    'processor_data': processor_data
                }, f)
            
            print(f"💾 Модель сохранена в: {CalculatorConfig.MODEL_PATH}")
            print(f"💾 Scaler сохранен в: {CalculatorConfig.SCALER_PATH}")
        except Exception as e:
            print(f"❌ Ошибка сохранения модели: {e}")
    
    def load_model(self):
        try:
            if not os.path.exists(CalculatorConfig.MODEL_PATH) or not os.path.exists(CalculatorConfig.SCALER_PATH):
                print(f"❌ Файлы модели не найдены")
                return False
            
            # Загружаем нейронную сеть
            self.model = NeuralNetworkModel(input_dim=len(CalculatorConfig.FEATURE_COLUMNS))
            self.model.model = load_model(CalculatorConfig.MODEL_PATH)
            
            # Загружаем scaler и данные процессора
            with open(CalculatorConfig.SCALER_PATH, 'rb') as f:
                saved_data = pickle.load(f)
            
            self.data_processor.scaler = saved_data['scaler']
            self.data_processor.is_scaler_fitted = saved_data['is_scaler_fitted']
            self.data_processor.label_encoders = saved_data['processor_data']['label_encoders']
            self.data_processor.price_stats = saved_data['processor_data'].get('price_stats', {})
            
            print(f"📂 Модель загружена из: {CalculatorConfig.MODEL_PATH}")
            return True
        except Exception as e:
            print(f"❌ Ошибка загрузки модели: {e}")
            return False
    
    def predict_probability(self, order_features, bid_price):
        if self.model is None:
            raise ValueError("Модель не обучена!")
        
        feature_dict = order_features.copy()
        feature_dict['price_bid_local'] = float(bid_price)
        feature_dict['price_ratio'] = float(bid_price / feature_dict['price_start_local'] if feature_dict['price_start_local'] > 0 else 1)
        
        feature_df = pd.DataFrame([feature_dict])[CalculatorConfig.FEATURE_COLUMNS]
        
        # Масштабирование признаков
        feature_scaled = self.data_processor.scale_features(feature_df)
        
        probability = self.model.predict_proba(feature_scaled)[0]
        return max(0.0, min(1.0, probability))

# Калькулятор цен с нейронной сетью
# main.py (исправленная часть класса NeuralPriceCalculator)

# main.py (исправленная часть класса NeuralPriceCalculator)

class NeuralPriceCalculator:
    def __init__(self):
        self.price_optimizer = PriceOptimizer()
        self.is_model_loaded = False
        
    def load_model(self):
        """Загрузка модели при инициализации"""
        if os.path.exists(CalculatorConfig.MODEL_PATH) and os.path.exists(CalculatorConfig.SCALER_PATH):
            print("🔄 Загрузка обученной модели...")
            self.is_model_loaded = self.price_optimizer.load_model()
            if self.is_model_loaded:
                print("✅ Модель успешно загружена!")
            else:
                print("❌ Не удалось загрузить модель")
        else:
            print("📝 Модель не найдена, необходимо обучить модель")
    
    def train_model(self):
        """Обучение модели на данных из CSV"""
        try:
            df = pd.read_csv(CalculatorConfig.DATA_PATH)
            print(f"✅ Данные загружены: {len(df)} строк")
            
            success, metrics = self.price_optimizer.fit(df)
            if success:
                self.is_model_loaded = True
                return True, metrics
            else:
                return False, None
        except Exception as e:
            print(f"❌ Ошибка обучения: {e}")
            return False, None
    
    def calculate_optimal_price(self, order_data):
        """Основная функция расчета оптимальной цены с нейронной сетью"""
        if not self.is_model_loaded:
            raise ValueError("Модель не загружена! Сначала обучите или загрузите модель.")
        
        current_price = order_data.current_price or order_data.price_start_local
        
        # Подготавливаем признаки заказа
        order_features = self.price_optimizer.data_processor.prepare_order_features({
            'distance_in_meters': order_data.distance_in_meters,
            'duration_in_seconds': order_data.duration_in_seconds,
            'pickup_in_meters': order_data.pickup_in_meters,
            'pickup_in_seconds': order_data.pickup_in_seconds,
            'price_start_local': order_data.price_start_local,
            'driver_rating': order_data.driver_rating,
            'carname': order_data.carname,
            'carmodel': order_data.carmodel,
            'platform': order_data.platform,
            'order_timestamp': order_data.order_timestamp or datetime.now().isoformat()
        })
        
        # Рассчитываем базовую стоимость поездки
        base_cost = self._calculate_base_cost(order_data)
        
        # Находим оптимальную цену
        optimal_price = self._find_realistic_optimal_price(order_features, order_data.price_start_local, base_cost)
        
        # Рассчитываем стратегии
        strategies = self._calculate_realistic_strategies(order_features, current_price, optimal_price, order_data.price_start_local, base_cost)
        
        return strategies
    
    def _calculate_base_cost(self, order_data):
        """Расчет базовой стоимости поездки на основе расстояния и времени"""
        # Стоимость за километр (в рублях)
        cost_per_km = 15
        # Стоимость за минуту (в рублях)
        cost_per_minute = 2
        # Минимальная стоимость поездки
        min_cost = 80
        
        distance_km = order_data.distance_in_meters / 1000
        duration_minutes = order_data.duration_in_seconds / 60
        
        base_cost = (distance_km * cost_per_km) + (duration_minutes * cost_per_minute)
        
        # Учитываем время подачи (чем дольше ждать, тем дороже)
        pickup_minutes = order_data.pickup_in_seconds / 60
        if pickup_minutes > 5:
            base_cost += (pickup_minutes - 5) * 1  # +1 рубль за каждую минуту ожидания сверх 5 минут
        
        # Учитываем рейтинг водителя
        rating_bonus = (order_data.driver_rating - 4.0) * 0.1  # +10% за каждый балл выше 4.0
        base_cost *= (1 + rating_bonus)
        
        return max(min_cost, base_cost)
    
    def _find_realistic_optimal_price(self, order_features, base_price, base_cost):
        """Поиск реалистичной оптимальной цены"""
        # Определяем разумный диапазон цен
        min_price = max(50, base_cost * 0.8, base_price * 0.7)
        max_price = min(2000, base_cost * 2.0, base_price * 2.0)
        
        best_price = base_price
        best_income = 0
        
        # Тестируем цены с шагом
        test_prices = np.linspace(min_price, max_price, 30)
        
        for test_price in test_prices:
            test_price = float(round(test_price))
            try:
                prob = self.price_optimizer.predict_probability(order_features, test_price)
                
                # Корректируем вероятность для более реалистичных результатов
                adjusted_prob = self._adjust_probability(prob, test_price, base_cost)
                
                income = adjusted_prob * test_price
                
                if income > best_income:
                    best_income = income
                    best_price = test_price
            except Exception as e:
                continue
        
        return best_price
    
    def _adjust_probability(self, raw_prob, price, base_cost):
        """Корректировка вероятности для более реалистичных результатов"""
        # Базовые корректировки
        adjusted_prob = raw_prob
        
        # Корректировка на основе отношения цены к базовой стоимости
        price_ratio = price / base_cost if base_cost > 0 else 1
        
        if price_ratio > 1.5:
            # Сильно завышенная цена - сильно снижаем вероятность
            adjusted_prob *= 0.3
        elif price_ratio > 1.2:
            # Завышенная цена - умеренно снижаем вероятность
            adjusted_prob *= 0.7
        elif price_ratio < 0.8:
            # Низкая цена - немного увеличиваем вероятность
            adjusted_prob = min(0.95, adjusted_prob * 1.1)
        
        # Гарантируем разумные пределы вероятности
        adjusted_prob = max(0.05, min(0.95, adjusted_prob))
        
        return adjusted_prob
    
    def _calculate_realistic_strategies(self, order_features, current_price, optimal_price, base_price, base_cost):
        """Расчет реалистичных стратегий ценообразования"""
        strategies = {}
        
        # 1. ЭКОНОМ (конкурентная цена)
        economy_price = max(int(round(base_cost * 0.9)), 80)
        economy_prob = self._get_adjusted_probability(order_features, economy_price, base_cost)
        economy_income = economy_prob * economy_price
        
        # 2. ТЕКУЩАЯ (текущая цена пользователя)
        current_prob = self._get_adjusted_probability(order_features, current_price, base_cost)
        current_income = current_prob * current_price
        
        # 3. ОПТИМАЛЬНАЯ (максимальный ожидаемый доход)
        optimal_prob = self._get_adjusted_probability(order_features, optimal_price, base_cost)
        optimal_income = optimal_prob * optimal_price
        
        # 4. ПРЕМИУМ (премиальная цена)
        premium_price = min(int(round(base_cost * 1.3)), 1500)
        premium_prob = self._get_adjusted_probability(order_features, premium_price, base_cost)
        premium_income = premium_prob * premium_price
        
        strategies["ЭКОНОМ"] = {
            'price': economy_price,
            'probability': float(round(economy_prob, 3)),
            'income': float(round(economy_income, 2)),
            'description': f'Конкурентная цена (-10% от расчетной стоимости {int(base_cost)} руб)'
        }
        
        strategies["ТЕКУЩАЯ"] = {
            'price': int(round(current_price)),
            'probability': float(round(current_prob, 3)),
            'income': float(round(current_income, 2)),
            'description': 'Ваша текущая цена'
        }
        
        strategies["ОПТИМАЛЬНАЯ"] = {
            'price': int(round(optimal_price)),
            'probability': float(round(optimal_prob, 3)),
            'income': float(round(optimal_income, 2)),
            'description': 'Цена с максимальным ожидаемым доходом'
        }
        
        strategies["ПРЕМИУМ"] = {
            'price': premium_price,
            'probability': float(round(premium_prob, 3)),
            'income': float(round(premium_income, 2)),
            'description': f'Премиальная цена (+30% от расчетной стоимости {int(base_cost)} руб)'
        }
        
        return strategies
    
    def _get_adjusted_probability(self, order_features, price, base_cost):
        """Получение скорректированной вероятности"""
        raw_prob = self.price_optimizer.predict_probability(order_features, price)
        return self._adjust_probability(raw_prob, price, base_cost)

# Создаем FastAPI приложение
app = FastAPI(
    title="Taxi Price Optimizer API (Neural Network)",
    description="API для оптимизации цен такси с использованием нейронной сети",
    version="2.0.0"
)

# Глобальный экземпляр калькулятора
calculator = NeuralPriceCalculator()

# Загружаем модель при старте приложения
@app.on_event("startup")
async def startup_event():
    calculator.load_model()

@app.get("/")
async def root():
    """Корневой endpoint"""
    model_status = "загружена" if calculator.is_model_loaded else "не загружена"
    return {
        "message": "Taxi Price Optimizer API (Neural Network)",
        "version": "2.0.0",
        "model_status": model_status,
        "endpoints": {
            "optimize": "POST /optimize - расчет оптимальных ценовых стратегий",
            "train": "POST /train - обучение нейронной сети",
            "health": "GET /health - проверка работоспособности",
            "calculator": "GET /calculator - веб-интерфейс калькулятора"
        }
    }

@app.post("/optimize", response_model=OptimizationResponse)
async def optimize_price(order_data: OrderData):
    """
    Расчет оптимальных ценовых стратегий для заказа с использованием нейронной сети
    """
    try:
        strategies = calculator.calculate_optimal_price(order_data)
        
        return OptimizationResponse(
            success=True,
            strategies=strategies
        )
        
    except ValueError as e:
        return OptimizationResponse(
            success=False,
            message=str(e)
        )
    except Exception as e:
        return OptimizationResponse(
            success=False,
            message=f"Ошибка оптимизации: {str(e)}"
        )

@app.post("/train", response_model=TrainingResponse)
async def train_model():
    """
    Обучение нейронной сети на данных из train.csv
    """
    try:
        success, metrics = calculator.train_model()
        
        if success:
            return TrainingResponse(
                success=True,
                message="Модель успешно обучена и сохранена",
                metrics=metrics
            )
        else:
            return TrainingResponse(
                success=False,
                message="Ошибка при обучении модели"
            )
            
    except Exception as e:
        return TrainingResponse(
            success=False,
            message=f"Ошибка обучения: {str(e)}"
        )

@app.get("/health")
async def health_check():
    """Проверка здоровья API"""
    return {
        "status": "healthy",
        "model_loaded": calculator.is_model_loaded,
        "timestamp": datetime.now().isoformat()
    }

@app.get("/example")
async def get_example():
    """Пример данных для тестирования"""
    return {
        "example_order": {
            "distance_in_meters": 1500,
            "duration_in_seconds": 600,
            "pickup_in_meters": 500,
            "pickup_in_seconds": 300,
            "price_start_local": 100,
            "driver_rating": 4.5,
            "carname": "Toyota",
            "carmodel": "Camry",
            "platform": "uber",
            "current_price": 120
        }
    }

@app.get("/calculator")
async def calculator_interface():
    """Простой веб-интерфейс для калькулятора"""
    html_content = """
    <!DOCTYPE html>
    <html>
    <head>
        <title>Калькулятор цен такси (Нейронная сеть)</title>
        <style>
            body { font-family: Arial, sans-serif; margin: 40px; }
            .container { max-width: 700px; margin: 0 auto; }
            .form-group { margin-bottom: 15px; }
            label { display: block; margin-bottom: 5px; font-weight: bold; }
            input { width: 100%; padding: 8px; margin-bottom: 10px; }
            button { background: #007bff; color: white; padding: 10px 20px; border: none; cursor: pointer; }
            .result { margin-top: 20px; padding: 15px; background: #f8f9fa; border-radius: 5px; }
            .strategy { margin: 10px 0; padding: 10px; border-radius: 5px; }
            .economy { border-left: 4px solid #28a745; background: #f8fff9; }
            .current { border-left: 4px solid #007bff; background: #f8f9ff; }
            .optimal { border-left: 4px solid #ffc107; background: #fffbf0; }
            .premium { border-left: 4px solid #dc3545; background: #fff5f5; }
            .model-status { padding: 10px; border-radius: 5px; margin-bottom: 20px; }
            .model-loaded { background: #d4edda; color: #155724; }
            .model-not-loaded { background: #f8d7da; color: #721c24; }
            .best-strategy { border: 2px solid #28a745; background: #e8f5e8; }
        </style>
    </head>
    <body>
        <div class="container">
            <h1>🧮 Калькулятор оптимальной цены такси (Нейронная сеть)</h1>
            
            <div id="modelStatus" class="model-status">
                Статус модели: загрузка...
            </div>

            <form id="priceForm">
                <div class="form-group">
                    <h3>📏 Параметры поездки</h3>
                    <label>Расстояние (метры):</label>
                    <input type="number" name="distance_in_meters" value="1500" required>
                    
                    <label>Длительность (секунды):</label>
                    <input type="number" name="duration_in_seconds" value="600" required>
                    
                    <label>Расстояние до подачи (метры):</label>
                    <input type="number" name="pickup_in_meters" value="500" required>
                    
                    <label>Время до подачи (секунды):</label>
                    <input type="number" name="pickup_in_seconds" value="300" required>
                </div>

                <div class="form-group">
                    <h3>💰 Цены</h3>
                    <label>Начальная цена (руб):</label>
                    <input type="number" name="price_start_local" value="100" required>
                    
                    <label>Текущая цена (руб):</label>
                    <input type="number" name="current_price" value="120">
                </div>

                <div class="form-group">
                    <h3>🚗 Дополнительно</h3>
                    <label>Рейтинг водителя (0-5):</label>
                    <input type="number" name="driver_rating" min="0" max="5" step="0.1" value="4.5">
                    
                    <label>Марка автомобиля:</label>
                    <input type="text" name="carname" value="Toyota">
                    
                    <label>Модель автомобиля:</label>
                    <input type="text" name="carmodel" value="Camry">
                    
                    <label>Платформа:</label>
                    <input type="text" name="platform" value="uber">
                </div>

                <button type="submit" id="calculateBtn">🎯 Рассчитать оптимальные цены</button>
            </form>

            <div id="result" class="result" style="display:none;"></div>
        </div>

        <script>
            // Проверка статуса модели
            async function checkModelStatus() {
                try {
                    const response = await fetch('/health');
                    const data = await response.json();
                    const statusElement = document.getElementById('modelStatus');
                    
                    if (data.model_loaded) {
                        statusElement.textContent = '✅ Модель нейронной сети загружена и готова к работе';
                        statusElement.className = 'model-status model-loaded';
                    } else {
                        statusElement.textContent = '❌ Модель не загружена. Обучите модель через POST /train';
                        statusElement.className = 'model-status model-not-loaded';
                    }
                } catch (error) {
                    document.getElementById('modelStatus').textContent = '❌ Ошибка проверки статуса модели';
                }
            }

            document.getElementById('priceForm').addEventListener('submit', async function(e) {
                e.preventDefault();
                
                const formData = new FormData(this);
                const data = Object.fromEntries(formData);
                
                // Конвертируем числа
                data.distance_in_meters = parseFloat(data.distance_in_meters);
                data.duration_in_seconds = parseFloat(data.duration_in_seconds);
                data.pickup_in_meters = parseFloat(data.pickup_in_meters);
                data.pickup_in_seconds = parseFloat(data.pickup_in_seconds);
                data.price_start_local = parseFloat(data.price_start_local);
                data.current_price = parseFloat(data.current_price);
                data.driver_rating = parseFloat(data.driver_rating);

                try {
                    const response = await fetch('/optimize', {
                        method: 'POST',
                        headers: {
                            'Content-Type': 'application/json',
                        },
                        body: JSON.stringify(data)
                    });

                    const result = await response.json();
                    
                    if (result.success) {
                        let html = '<h3>✅ Результаты расчета (Нейронная сеть):</h3>';
                        let bestIncome = 0;
                        let bestStrategy = '';
                        
                        // Находим стратегию с максимальным доходом
                        for (const [strategy, info] of Object.entries(result.strategies)) {
                            if (info.income > bestIncome) {
                                bestIncome = info.income;
                                bestStrategy = strategy;
                            }
                        }
                        
                        for (const [strategy, info] of Object.entries(result.strategies)) {
                            const isBest = strategy === bestStrategy;
                            const strategyClass = strategy.toLowerCase();
                            const extraClass = isBest ? ' best-strategy' : '';
                            
                            html += `
                                <div class="strategy ${strategyClass}${extraClass}">
                                    ${isBest ? '<strong>🏆 ЛУЧШАЯ СТРАТЕГИЯ</strong><br>' : ''}
                                    <strong>${strategy}</strong><br>
                                    💰 Цена: ${info.price} руб<br>
                                    📈 Вероятность принятия: ${(info.probability * 100).toFixed(1)}%<br>
                                    💵 Ожидаемый доход: ${info.income.toFixed(2)} руб<br>
                                    📝 ${info.description}
                                </div>
                            `;
                        }
                        document.getElementById('result').innerHTML = html;
                        document.getElementById('result').style.display = 'block';
                    } else {
                        document.getElementById('result').innerHTML = '❌ Ошибка: ' + result.message;
                        document.getElementById('result').style.display = 'block';
                    }
                } catch (error) {
                    document.getElementById('result').innerHTML = '❌ Ошибка подключения: ' + error;
                    document.getElementById('result').style.display = 'block';
                }
            });

            // Проверить статус модели при загрузке
            checkModelStatus();
        </script>
    </body>
    </html>
    """
    return HTMLResponse(html_content)

# Запуск сервера
if __name__ == "__main__":
    import uvicorn
    print("🚀 Запуск Taxi Price Optimizer API (Neural Network)...")
    print("📚 Документация: http://localhost:8000/docs")
    print("🧮 Веб-интерфейс: http://localhost:8000/calculator")
    print("🛑 Для остановки: Ctrl+C")
    
    uvicorn.run(app, host="0.0.0.0", port=8000)