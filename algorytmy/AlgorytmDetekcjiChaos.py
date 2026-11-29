
import sys  # do sys.exit, jezeli problem z otwarciem kamery
import time  # do odmierzania interwalu 5 sekund
import numpy as np
import cv2  # Biblioteka OpenCV do filtrów wizyjnych


# metoda: Chaos krawędzi (entropia kierunkow gradientu)


# Idea działania: równy wydruk 3D tez ma duzo krawedzi (warstwy, wzor), ale sa one
# uporządkowane - biegną mniej wiecej w tych samych kierunkach (np. poziomo)

# Spaghetti to splatane nitki biegnace we wszystkich kierunkach losowo
# Dlatego zamiast mierzyc "ile jest krawedzi" mierzymy jak losowe sa ich
# kierunki -> lokalna entropia orientacji gradientu


# Wysoka entropia (kierunki rozrzucone rownomiernie) + wystarczajaca ilosc krawedzi = chaos = błąd spaghetti



# Parametry dobrane przez optymalizację metodą prób i błędów

# na zbiorze zdjęć defektów spaghetti znalezionych w internecie oraz kilku własnych zdjęciach
# chcemy aby aglorytm był uniwersalny i dobrze działał na róznych drukarkach, w róznych miejscach,
# warunkach oświetlenia

# Parametry detekcji
SIGMA = 2                 # rozmycie Gaussa (sigma) przed liczeniem gradientow
LICZBA_BINOW = 12         # na ile przedzialow kierunku dzielimy orientacje (0 - 180 stopni) na 12 częśći po 15 stopni
OKNO = 81                 # rozmiar lokalnego okna analizy (px)
PROG_MAGNITUDY = 40.0     # minimalna sila gradientu, zeby piksel liczyl sie jako krawedz
PROG_ENTROPII = 0.93      # 0-1 - jak losowe maja byc kierunki (1 = pelny chaos)



# PROG_GESTOSCI: prog SZEROKI - wyznacza caly (luzniejszy) obszar splotu.
# PROG_GESTOSCI_DEFEKTU: prog RDZENIA - bardzo gesty rdzen, ktory MUSI istniec,
# aby caly obszar zostal uznany za defekt.
# Dzieki temu tlo o umiarkowanej teksturze (brak gestego rdzenia) jest odrzucane
# (zmniejsza szansę na fałszywy alarm), a prawdziwe spaghetti dostaje pelny bounding box
# obejmujące je całe, a nie tylko najgęstszy fragment
PROG_GESTOSCI = 0.24          # prog szeroki (obszar kandydujacy)
PROG_GESTOSCI_DEFEKTU = 0.55  # prog rdzenia (musi wystapic w obszarze)

# Filtrowanie obszarow do wyswietlenia - w ten sposób odrzucamy małe defekty np. z tła
MAX_DEFEKTOW = 3          # ile najwiekszych obszarow pokazac
MIN_POLE_DEFEKTU = 4000   # px^2 - mniejsze obszary ignorujemy jako szum

# Stala szerokosc robocza analizy - parametry w pikselach zachowuja sie tak samo
# niezaleznie od rozdzielczosci kamery (klatka jest skalowana do tej szerokosci)
SZEROKOSC_ROBOCZA = 1280


def analizuj_klatke(img_bgr):
    # Normalizacja rozdzielczosci: analizujemy na stalej szerokosci roboczej,
    # zeby parametry w pikselach (OKNO, MIN_POLE, magnituda) dzialaly tak samo
    # niezaleznie od rozdzielczosci kamery. Bounding boxy skalujemy potem z powrotem.
    oryginal = img_bgr  # w opencv mamy bgr zamiast rgb
    h0, w0 = img_bgr.shape[:2]

    if w0 > SZEROKOSC_ROBOCZA:
        skala = SZEROKOSC_ROBOCZA / w0
        img_bgr = cv2.resize(img_bgr, (SZEROKOSC_ROBOCZA, int(round(h0 * skala))))
    else:
        skala = 1.0

    # Orientacje gradientu liczymy na jasnosci - kierunek krawedzi jest
    # niezalezny od koloru, a praca na 1 kanale jest szybsza i stabilniejsza
    img_szary = cv2.cvtColor(img_bgr, cv2.COLOR_BGR2GRAY)
    img_gauss = cv2.GaussianBlur(img_szary, ksize=(0, 0), sigmaX=SIGMA, sigmaY=SIGMA)

    # Filtr Sobela - wykrywa krawędzie, uwydatniając nagłe przejścia między jasnymi a ciemnymi pikselami
    gx = cv2.Sobel(img_gauss, cv2.CV_32F, 1, 0, ksize=3)
    gy = cv2.Sobel(img_gauss, cv2.CV_32F, 0, 1, ksize=3)

    magnituda = cv2.magnitude(gx, gy)   # jak wyraźna ta krawędź
    kierunek = np.rad2deg(np.arctan2(gy, gx)) % 180.0   # pod jakim kątem ta krawędź

    # Liczymy tylko piksele z wyrazna krawedzia (reszta to plaskie tlo / szum)
    magnituda_silna = np.where(magnituda >= PROG_MAGNITUDY, magnituda, 0.0).astype(np.float32)

    # Dla kazdego przedzialu kierunku budujemy lokalna sume sily krawedzi w tym kierunku
    # boxFilter z normalize=False to po prostu lokalna suma w oknie OKNOxOKNO
    szerokosc_bina = 180.0 / LICZBA_BINOW
    sumy_binow = []

    # Logika sortowania krawędzi ze względu na kierunek
    for i in range(LICZBA_BINOW):
        dolna = i * szerokosc_bina
        gorna = (i + 1) * szerokosc_bina
        maska_bina = (kierunek >= dolna) & (kierunek < gorna)
        waga = (maska_bina.astype(np.float32)) * magnituda_silna
        lokalna_suma = cv2.boxFilter(waga, cv2.CV_32F, (OKNO, OKNO), normalize=False)
        sumy_binow.append(lokalna_suma)


    sumy_binow = np.stack(sumy_binow, axis=0)         # ksztalt: (LICZBA_BINOW, H, W)
    suma_calkowita = sumy_binow.sum(axis=0) + 1e-6    # dodajemy 0.000001 zeby nie dzielic przez 0 jak w oknie nie bedzie zadnej krawedzi

    # poprawny wydruk 3D - np. poziomie linie (wartswy), większość krawędzi w jednym kierunku - niska entropia 
    # błędny wydruk 3D (spaghetti) - krawędzie biegną we wszystkich kierunkach - wysoka entropia

    p = sumy_binow / suma_calkowita
    log_p = np.log(np.where(p > 0, p, 1.0))           # log(1)=0 dla pustych binow (bez ostrzezen)
    entropia = -np.sum(p * log_p, axis=0)
    entropia_norm = entropia / np.log(LICZBA_BINOW)   # normalizacja do zakresu 0-1

    # Lokalna gestosc krawedzi - chaos ma sens tylko tam, gdzie krawedzi jest duzo
    obecnosc_krawedzi = (magnituda_silna > 0).astype(np.float32)
    gestosc_krawedzi = cv2.boxFilter(obecnosc_krawedzi, cv2.CV_32F, (OKNO, OKNO), normalize=True)

    # kandydat - szeroki obszar gdzie jest jakiś chaos i jakieś krawędzie
    kandydat = ((entropia_norm > PROG_ENTROPII) &
                (gestosc_krawedzi > PROG_GESTOSCI)).astype(np.uint8)

    # Czyszczenie: otwarcie (usun szum) + domkniecie (zlacz pobliskie fragmenty)
    okno_szum = 30
    jadro_czyszczace = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (okno_szum, okno_szum))
    kandydat = cv2.morphologyEx(kandydat, cv2.MORPH_OPEN, jadro_czyszczace)
    kandydat = cv2.morphologyEx(kandydat, cv2.MORPH_CLOSE, jadro_czyszczace)

    # rdzeń - tu musi być bardzo gęsta sieć krawędzi, żeby uznać to za prawdziwy defekt (nie szum)
    rdzen = ((gestosc_krawedzi >= PROG_GESTOSCI_DEFEKTU) & (kandydat == 1)).astype(np.uint8)

    # akceptujemy te spojne obszary kandydata, ktore zawieraja rdzen (i sa dostatecznie duze)
    # Bounding box obejmuje wtedy caly defekt spaghetti, a nie tylko jego najgestszy fragment (rdzen)

    liczba, etykiety = cv2.connectedComponents(kandydat)
    obszar_bledu = np.zeros_like(kandydat)
    kontury = []
    for etyk in range(1, liczba):
        maska_skladowej = (etykiety == etyk)
        pole = int(np.count_nonzero(maska_skladowej))
        if pole < MIN_POLE_DEFEKTU:
            continue
        if not np.any(rdzen[maska_skladowej]):
            continue  # brak gestego rdzenia -> to nie defekt (odrzucamy tlo)
        obszar_bledu[maska_skladowej] = 1
        skladowa_uint = maska_skladowej.astype(np.uint8)
        kon, _ = cv2.findContours(skladowa_uint, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        kontury.extend(kon)

    # Sortujemy od najwiekszego obszaru (glowne defekty na poczatku)
    kontury.sort(key=cv2.contourArea, reverse=True)

    # Zostawiamy tylko kilka glownych defektow, aby odsiać szumy
    if MAX_DEFEKTOW is not None:
        kontury = kontury[:MAX_DEFEKTOW]

    # Bounding boxy skalujemy z powrotem do rozdzielczosci oryginalnej klatki
    inv = 1.0 / skala
    bounding_boxes = []
    for k in kontury:
        x, y, w, h = cv2.boundingRect(k)
        bounding_boxes.append((int(x * inv), int(y * inv), int(w * inv), int(h * inv)))
    wykryto = len(bounding_boxes) > 0

    # Wizualizacja na oryginalnej klatce - zaznaczamy czerwonymi prostokątami wykryte obszary chaosu (spaghetti)
    wynik = oryginal.copy()
    if wykryto:
        for (x, y, w, h) in bounding_boxes:
            cv2.rectangle(wynik, (x, y), (x + w, y + h), (0, 0, 255), 3)
            cv2.putText(wynik, "spaghetti", (x, max(y - 10, 15)),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2, cv2.LINE_AA)
        print(f"Wykryto chaos (spaghetti) w {len(bounding_boxes)} miejscach")
    else:
        cv2.putText(wynik, "Brak bledow", (10, 30),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 200, 0), 2, cv2.LINE_AA)
        print("Nie wykryto bledu spaghetti.")

    # Podglad mapy chaosu (entropia tam, gdzie sa krawedzie) - przydatne do strojenia progow

    # Podnosimy entropię do 4 potęgi - ma to na celu podbić różnicę między umiarkowanym chaosem (np. tło)
    # a bardzo wysokim chaosem (spaghetti), co ułatwia wizualną kalibrację progów
    entropia_podbita = entropia_norm ** 4 

    
    mapa_chaosu = (entropia_podbita * (gestosc_krawedzi > PROG_GESTOSCI) * 255).astype(np.uint8)
    # paleta kolorów turbo ładnie uwydatnia defekty
    mapa_chaosu = cv2.applyColorMap(mapa_chaosu, cv2.COLORMAP_TURBO)



    return wynik, mapa_chaosu, wykryto





def main():
    kamera = cv2.VideoCapture(0)

    if not kamera.isOpened():
        print("Nie udalo sie otworzyc kamery (cv2.VideoCapture(0)).")
        sys.exit(1)

    print("Tryb detekcji na żywo.")
    print("  q = wyjscie")
    print("Co 5 sekund klatka zostanie zamrozona i przeanalizowana.")


    # dajemy przedział czasowy między analizami, aby urządzenie było w stanie je przeanalizować
    INTERWAL = 5.0
    WYMAGANE_WYKRYCIA = 5
    kolejne_wykrycia = 0

    czas_ostatniej_analizy = time.monotonic()

    while True:
        ok, klatka = kamera.read()
        if not ok:
            print("Nie udalo sie pobrac klatki z kamery.")
            break

        cv2.imshow("Podglad na zywo (kamera)", klatka)

        teraz = time.monotonic()

        if teraz - czas_ostatniej_analizy >= INTERWAL:
            czas_ostatniej_analizy = teraz

            wynik, mapa_chaosu, wykryto = analizuj_klatke(klatka.copy())

            if wykryto:
                kolejne_wykrycia += 1

                if kolejne_wykrycia < WYMAGANE_WYKRYCIA:
                    print(f"Podejrzenie defektu: " f"{kolejne_wykrycia}/{WYMAGANE_WYKRYCIA}")
                elif kolejne_wykrycia == WYMAGANE_WYKRYCIA:
                    print("POTWIERDZONY DEFEKT — 5 wykryc z rzedu.")
            else:
                kolejne_wykrycia = 0
                print("Brak wykrycia — licznik wyzerowany.")

            cv2.imshow("Wynik detekcji (co 5 s)", wynik)
            cv2.imshow("Mapa chaosu (entropia kierunkow)", mapa_chaosu)

        klawisz = cv2.waitKey(30) & 0xFF
        if klawisz == ord('q'):
            break


    kamera.release()
    cv2.destroyAllWindows()


main()
