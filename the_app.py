from flask import Flask, render_template, request, send_file
import pandas as pd
import numpy as np
import matplotlib
matplotlib.use('Agg')  # Set the backend to 'Agg' to avoid GUI-related issues
import matplotlib.pyplot as plt
from sklearn.preprocessing import MinMaxScaler
from tensorflow.keras.models import Sequential
from tensorflow.keras.layers import LSTM, Dense
import os

app = Flask(__name__)

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    if request.method == 'POST':
        code_com = request.form['company_code'].upper()
        # Try to find the CSV file in the archive/stocks directory
        # Based on the directory structure, we know the files are in archive/stocks/
        csv_paths = [
            os.path.join("archive", "stocks", f"{code_com}.csv"),  # Uppercase symbol (e.g., AAPL.csv)
            os.path.join("archive", "stocks", f"{code_com.lower()}.csv"),  # Lowercase symbol (e.g., aapl.csv)
            os.path.join("archive", "etfs", f"{code_com}.csv"),  # Check ETFs directory
            os.path.join("archive", "etfs", f"{code_com.lower()}.csv")  # Check ETFs with lowercase
        ]
        
        # Add debug information
        print(f"Searching for stock data with symbol: {code_com}")
        print("Checking paths:")
        for path in csv_paths:
            exists = "(exists)" if os.path.exists(path) else "(not found)"
            print(f"- {path} {exists}")
        
        df = None
        for path in csv_paths:
            if os.path.exists(path):
                df = pd.read_csv(path)
                break
                
        if df is None:
            return render_template('index.html', 
                                error=f"Could not find data for {code_com}. Please try another symbol.")
            

        # Convert date format
        df["Date"] = pd.to_datetime(df["Date"], format="%Y-%m-%d")
        df.set_index('Date', inplace=True)

        # Save Close Price plot
        plt.figure(figsize=(10, 5))
        plt.plot(df["Close"], label='Close Price history')
        plt.title('Close Price History')
        plt.legend()
        plt.savefig('static/close_price.png')
        plt.close()

        # Save Volume plot
        plt.figure(figsize=(10, 5))
        df['Volume'].plot()
        plt.ylabel('Volume')
        plt.title("Sales Volume")
        plt.savefig('static/volume.png')
        plt.close()

        # Save Moving Averages plot
        ma_day = [10, 20, 50]
        for ma in ma_day:
            df[f"MA for {ma} days"] = df['Adj Close'].rolling(ma).mean()

        df[['Adj Close', 'MA for 10 days', 'MA for 20 days', 'MA for 50 days']].plot()
        plt.title('Moving Averages')
        plt.savefig('static/moving_avg.png')
        plt.close()

        # Prepare dataset for LSTM
        data = df.sort_index(ascending=True)
        new_dataset = pd.DataFrame(data[['Close']])
        
        final_dataset = new_dataset.values
        train_data, valid_data = final_dataset[:987], final_dataset[987:]

        # Scaling the data
        scaler = MinMaxScaler(feature_range=(0, 1))
        scaled_data = scaler.fit_transform(final_dataset)

        x_train, y_train = [], []
        for i in range(60, len(train_data)):
            x_train.append(scaled_data[i-60:i, 0])
            y_train.append(scaled_data[i, 0])

        x_train, y_train = np.array(x_train), np.array(y_train)
        x_train = np.reshape(x_train, (x_train.shape[0], x_train.shape[1], 1))

        # Build LSTM model
        lstm_model = Sequential([
            LSTM(units=50, return_sequences=True, input_shape=(x_train.shape[1], 1)),
            LSTM(units=50),
            Dense(1)
        ])
        lstm_model.compile(loss='mean_squared_error', optimizer='adam')
        lstm_model.fit(x_train, y_train, epochs=1, batch_size=1, verbose=2)

        # Save model
        lstm_model.save("saved_lstm_model.h5")

        # Prepare test data
        inputs_data = new_dataset[len(new_dataset) - len(valid_data) - 60:].values
        inputs_data = scaler.transform(inputs_data)
        X_test = [inputs_data[i-60:i, 0] for i in range(60, inputs_data.shape[0])]

        X_test = np.array(X_test)
        X_test = np.reshape(X_test, (X_test.shape[0], X_test.shape[1], 1))

        # Predict
        prediction_closing = lstm_model.predict(X_test)
        prediction_closing = scaler.inverse_transform(prediction_closing)

        # Store predictions
        valid_data_df = pd.DataFrame(valid_data, columns=['Close'])
        valid_data_df.loc[:, 'Predictions'] = prediction_closing  # Fix pandas warning

        # Save prediction plot
        plt.figure(figsize=(10, 5))
        plt.plot(valid_data_df["Close"], label="Actual")
        plt.plot(valid_data_df["Predictions"], label="Predicted")
        plt.legend()
        plt.savefig('static/predictions.png')
        plt.close()

        # Return results to frontend
        return render_template('index.html', 
                               prediction_table=valid_data_df.to_html(),
                               close_price_img="static/close_price.png",
                               volume_img="static/volume.png",
                               moving_avg_img="static/moving_avg.png",
                               predictions_img="static/predictions.png")

if __name__ == "__main__":
    app.run(debug=True)
