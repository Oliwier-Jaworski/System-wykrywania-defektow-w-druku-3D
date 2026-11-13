
# Zatrzymanie bieżącego druku w drukarce Bambu Lab przez lokalnego "pośrednika" MQTT
# Sam protokół MQTT odbywa się na zasadzie publish-subscribe, więc ten skrypt publikuje komendę "pause"
# na odpowiedni topic, a drukarka subskrybuje ten topic i reaguje na otrzymaną komendę - w naszym przypadku pauza


import json
import ssl
import sys
import paho.mqtt.client as mqtt

# Konfiguracja danymi drukarki
# Wprowadzamy dane naszej drukarki odczytane z urządzenia
# Samą drukarkę nalezy przełączyć w tryb "Developer Mode" oraz włączyć w niej tryb LAN

PRINTER_IP = "          "        # IP drukarki w sieci LAN
ACCESS_CODE = "         "           # Access Code drukarki
SERIAL = "          "         # Numer seryjny drukarki


PORT = 8883     # standardowy port dla MQTTS (zabezpieczone MQTT)
TOPIC = f"device/{SERIAL}/request"      # topic, na który drukarka nasłuchuje

# Nasza komenda MQTT
# Komenda zatrzymania bieżącego druku
STOP_PAYLOAD = {
    "print": {
        "sequence_id": "0",
        "command": "pause", # zamiana na stop spowoduje całkowite kończenie druku, a nie tylko wstrzymanie
        # Jezeli po weryfikacji błędu będziemy chcieli przywrócić proces uzywamy "command": "resume"
        "param": "", 
    }
}



# funkcja wywoływana po nawiązaniu połączenia z drukarką
def on_connect(client, userdata, flags, rc, properties=None):

    if rc == 0:     # jezeli ten return code zwraca nam 0, to znaczy że połączenie zostało nawiązane poprawnie

        print("Połączono z drukarką. Wysyłam komendę PAUSE")
        client.publish(TOPIC, json.dumps(STOP_PAYLOAD))     # publikujemy naszą komendę na topic, na który drukarka nasłuchuje
        print("Komenda PAUSE wysłana.")
        client.disconnect()     # po wykonaniu akcji rozłączamy się z drukarką
    else:

        print(f"Błąd połączenia (kod {rc}). Sprawdź IP / Access Code / sieć.")  # jezeli return code inny od 0, to gdzieś jest problem
        sys.exit(1)


def main():

    client = mqtt.Client(mqtt.CallbackAPIVersion.VERSION2)  # tworzymy klienta MQTT, który będzie się komunikował z drukarką
    
    # podajemy dane do logowania, przykład dla drukarki Bambu Lab
    client.username_pw_set("bblp", ACCESS_CODE)  # Access code to nasze hasło

    # wyłączamy weryfikację, aby móc połączyć się z drukarką bez konieczności posiadania certyfikatu SSL
    client.tls_set(cert_reqs=ssl.CERT_NONE, tls_version=ssl.PROTOCOL_TLS_CLIENT)
    # wymuszamy to połączenie, poniewaź wiemy ze to nasze urządzenie
    client.tls_insecure_set(True)

    # wywołujemy funkcję on_connect po nawiązaniu połączenia z drukarką
    client.on_connect = on_connect

    try:

        client.connect(PRINTER_IP, PORT, keepalive=60)  # łączymy się z drukarką na podanym IP i porcie
        # keepalive utrzymuje połączenie aktywne przez 60s

        # Uruchamiamy pętlę, która będzie nasłuchiwać na zdarzenia (np. połączenie, rozłączenie, otrzymanie wiadomości)
        client.loop_forever()

    except Exception as e:

        # w razie problemów z połączeniem, wyświetlamy błąd i kończymy program
        print(f"Nie udało się połączyć: {e}")
        sys.exit(1)


main()