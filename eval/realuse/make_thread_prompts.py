#!/usr/bin/env python3
"""The reply-in-a-thread case: how the owner's fence emails were written.

A long chat holding the thread so far; the model writes the next message from a short
intent and matches the register around it. Each prompt here carries the person's earlier
message (the notes set's model-written message for that scenario and language, as in the
owner's thread, where earlier messages were model-written too), the other side's reply
(written for this set, plain and a little rough), and the intent. Test-only.

    python eval/realuse/make_thread_prompts.py fixtures/realuse/notes.jsonl > eval/realuse/thread_prompts.jsonl
"""
import json
import sys

LANG_NAMES = {"en": "English", "de": "German", "es": "Spanish", "fr": "French", "it": "Italian",
              "nl": "Dutch", "pl": "Polish", "pt": "Portuguese", "tr": "Turkish"}

# The other side's reply, and what the person wants to say next (their intent, in English
# as a person would type it to the chat).
REPLIES = {
    "followup": ("photo attached; the bin box is not fully closed; they have little experience with the Shelly; "
                 "they cannot take rubble; after the order the foreman comes to measure",
                 "say the bin box should be closed with doors to the street, ask to change the railing quote to vertical bars "
                 "without glass, say I know the Shelly wiring and ask them to connect it at installation, we bring a skip so "
                 "drop disposal from the quote", {
        "en": "Dear Mr Bandov, thank you for your mail. Attached the photo of the bin housing, the top flap can be turned. Unfortunately it is not completely closed. With the shelly we have not much experience yet. Rubble we can not take, only the old fence. After order we come with the foreman for exact measure. Kind regards",
        "de": "Sehr geehrte Familie, vielen Dank für Ihre Email. Im Anhang das Foto vom Mülltonengehäuse, die obere Klappe kann man umdrehen. Leider ist das Gehäse nicht komplett geschlossen. Mit Shelly haben wir noch nicht viel Erfahrung. Bauschutt können wir nicht entsorgen, nur den alten Zaun. Nach der Bestellung kommen wir mit dem Meister zum Feinaufmass. mfG",
        "es": "Estimado señor, gracias por su correo. Le adjunto la foto del cubre contenedores, la tapa de arriba se puede girar. No está cerrado del todo. Con el shelly no tenemos mucha experiencia. Los escombros no los podemos llevar, solo la valla vieja. Después del pedido vamos con el encargado a medir. Saludos",
        "fr": "Bonjour, merci pour votre mail. Ci-joint la photo du cache-poubelles, le couvercle du haut se retourne. Il n'est pas complètement fermé malheureusement. Avec le shelly on a pas beaucoup d'expérience. Les gravats on peut pas les reprendre, seulement l'ancienne clôture. Après commande on passe avec le chef pour le métré. Cordialement",
        "it": "Gentile cliente, grazie per la mail. In allegato la foto del copribidoni, il coperchio sopra si può girare. Purtroppo non è chiuso del tutto. Con lo shelly non abbiamo tanta esperienza. Le macerie non possiamo portarle via, solo la recinzione vecchia. Dopo l'ordine veniamo con il capo per le misure. Saluti",
        "nl": "Beste, bedankt voor uw mail. In de bijlage de foto van de kliko ombouw, de klep boven kan je omdraaien. Helaas is hij niet helemaal dicht. Met de shelly hebben we nog weinig ervaring. Puin kunnen wij niet meenemen alleen het oude hek. Na bestelling komen we met de uitvoerder voor inmeten. Groet",
        "pl": "Dzień dobry, dziękuję za maila. W załączniku zdjęcie wiaty na śmietniki, klapę na górze można obrócić. Niestety nie jest całkiem zamknięta. Z shelly nie mamy dużo doświadczenia. Gruzu nie możemy zabrać, tylko stary płot. Po zamówieniu przyjedziemy z majstrem na pomiar. Pozdrawiam",
        "pt": "Caro cliente, obrigado pelo email. Em anexo a foto do abrigo dos caixotes, a tampa de cima pode virar. Infelizmente não é totalmente fechado. Com o shelly não temos muita experiência. Entulho não podemos levar, só a vedação velha. Depois da encomenda vamos com o encarregado medir. Cumprimentos",
        "tr": "Merhaba, mailiniz için teşekkürler. Ekte çöp kutusu kabininin fotoğrafı, üst kapak çevrilebiliyor. Maalesef tam kapalı değil. Shelly ile pek tecrübemiz yok. Molozu alamıyoruz, sadece eski çiti. Siparişten sonra ustabaşı ile ölçüye geliriz. Saygılar",
    }),
    "doctor": ("next week only Tuesday 15:40 or Friday 8:10; the prescription was sent to the wrong pharmacy",
               "take Tuesday 15:40, ask them to send the prescription to the pharmacy on Main Street instead, thank them", {
        "en": "Hello, next week we only have tue 15:40 or fri 8:10. The prescription went to the pharmacy at the station, sorry. Which slot do you want? Practice team",
        "de": "Hallo, nächste Woche haben wir nur Di 15:40 oder Fr 8:10. Das Rezept ist an die Apotheke am Bahnhof gegangen, sorry. Welcher Termin? Ihr Praxisteam",
        "es": "Hola, la semana que viene solo tenemos mar 15:40 o vie 8:10. La receta se fue a la farmacia de la estación, perdón. Qué hora prefiere? Equipo de la consulta",
        "fr": "Bonjour, la semaine pro on a seulement mar 15h40 ou ven 8h10. L'ordonnance est partie à la pharmacie de la gare, désolé. Quel créneau ? Le secrétariat",
        "it": "Buongiorno, la prossima settimana abbiamo solo mar 15:40 o ven 8:10. La ricetta è andata alla farmacia della stazione, scusi. Quale orario? La segreteria",
        "nl": "Hallo, volgende week hebben we alleen di 15:40 of vr 8:10. Het recept is naar de apotheek bij het station gegaan, sorry. Welke tijd? De praktijk",
        "pl": "Dzień dobry, w przyszłym tyg mamy tylko wt 15:40 albo pt 8:10. Recepta poszła do apteki przy dworcu, przepraszamy. Który termin? Rejestracja",
        "pt": "Olá, para a semana só temos ter 15:40 ou sex 8:10. A receita foi para a farmácia da estação, desculpe. Que horário prefere? A receção",
        "tr": "Merhaba, haftaya sadece salı 15:40 veya cuma 8:10 var. Reçete istasyondaki eczaneye gitmiş, kusura bakmayın. Hangi saat? Muayenehane",
    }),
    "garage": ("they think it is the oil pressure sensor; Friday 8:00 is possible; no courtesy car free on Friday",
               "say Friday 8 is fine, ask if the sensor is covered since it came up right after their service, ask if a "
               "rental car could be arranged at their cost because I need the car Saturday", {
        "en": "Hi, probably the oil pressure sensor, happens on that engine. Fri 8:00 works. Courtesy cars all gone on friday sorry. Workshop",
        "de": "Hallo, wahrscheinlich der Öldrucksensor, kommt bei dem Motor vor. Fr 8:00 geht. Leihwagen sind am Freitag alle weg, sorry. Ihre Werkstatt",
        "es": "Hola, seguramente el sensor de presión de aceite, pasa en ese motor. El viernes a las 8 se puede. Coches de sustitución el viernes no quedan, lo siento. El taller",
        "fr": "Bonjour, sûrement le capteur de pression d'huile, ça arrive sur ce moteur. Ven 8h c'est possible. Plus de véhicule de prêt vendredi désolé. L'atelier",
        "it": "Salve, probabilmente il sensore pressione olio, capita su quel motore. Ven alle 8 va bene. Auto sostitutive venerdì sono tutte fuori, mi dispiace. L'officina",
        "nl": "Hoi, waarschijnlijk de oliedruksensor, komt vaker voor bij die motor. Vr 8:00 kan. Leenauto's zijn vrijdag allemaal weg, sorry. De garage",
        "pl": "Dzień dobry, pewnie czujnik ciśnienia oleju, zdarza się w tym silniku. Pt 8:00 może być. Aut zastępczych w piątek już nie ma, przykro mi. Warsztat",
        "pt": "Olá, deve ser o sensor de pressão do óleo, acontece nesse motor. Sexta às 8 dá. Carros de substituição na sexta já não há, lamento. A oficina",
        "tr": "Merhaba, muhtemelen yağ basınç sensörü, o motorda oluyor. Cuma 8:00 olur. Cuma ikame araç kalmadı maalesef. Servis",
    }),
    "rental": ("late check-in is fine; key box code 4821; street parking is paid, a garage 300 m away costs 12 a day; no travel cot",
               "thank them, ask for the address of the garage, ask if they know where to rent a travel cot nearby or if we may bring our own", {
        "en": "Hi! no problem with late arrival. key box code is 4821. parking on street is paid, there is a garage 300m away 12€/day. travel cot we dont have sorry. Ana",
        "de": "Hallo! Späte Ankunft kein Problem. Code Schlüsselbox 4821. Parken auf der Straße kostet, Parkhaus 300 m weiter 12€/Tag. Reisebett haben wir leider nicht. Ana",
        "es": "Hola! sin problema con la llegada tarde. el código de la caja es 4821. aparcar en la calle es de pago, hay un parking a 300m 12€/día. cuna de viaje no tenemos lo siento. Ana",
        "fr": "Bonjour ! pas de souci pour l'arrivée tardive. code boîte à clés 4821. le stationnement dans la rue est payant, parking à 300 m 12€/jour. lit parapluie on en a pas désolée. Ana",
        "it": "Ciao! nessun problema per l'arrivo tardi. codice cassetta 4821. parcheggio in strada a pagamento, c'è un garage a 300m 12€/giorno. lettino da viaggio non ce l'abbiamo scusate. Ana",
        "nl": "Hoi! late aankomst geen probleem. code sleutelkastje 4821. parkeren op straat is betaald, garage op 300m 12€/dag. campingbedje hebben we helaas niet. Ana",
        "pl": "Cześć! późny przyjazd nie ma problemu. kod do skrytki 4821. parking na ulicy płatny, garaż 300m dalej 12€/dzień. łóżeczka niestety nie mamy. Ana",
        "pt": "Olá! sem problema chegarem tarde. código da caixa 4821. estacionar na rua é pago, há um parque a 300m 12€/dia. berço de viagem não temos desculpe. Ana",
        "tr": "Merhaba! geç varış sorun değil. anahtar kutusu şifresi 4821. sokakta park ücretli, 300m ilerde otopark günlük 12€. portatif yatak maalesef yok. Ana",
    }),
    "boss": ("day off is fine but Meyer moved their meeting to Friday 11:00",
             "thank her, suggest Tom takes the Meyer meeting with my notes, or I join by phone for 30 minutes from the flat", {
        "en": "Hi, fine for the 12th. But Meyer just moved their meeting to fri 11:00. Can you sort that? Sarah",
        "de": "Hi, der 12. passt. Aber Meyer hat gerade das Meeting auf Fr 11 Uhr verschoben. Kannst du das klären? Sarah",
        "es": "Hola, el 12 vale. Pero meyer acaba de mover la reunión al vie 11:00. Lo puedes arreglar? Sara",
        "fr": "Salut, ok pour le 12. Mais meyer vient de décaler la réunion à ven 11h. Tu peux gérer ? Sarah",
        "it": "Ciao, il 12 va bene. Però meyer ha appena spostato la riunione a ven 11:00. Riesci a sistemare? Sara",
        "nl": "Hoi, de 12e is prima. Maar meyer heeft net de meeting naar vr 11:00 verzet. Kun jij dat regelen? Sarah",
        "pl": "Hej, 12 ok. Ale meyer właśnie przesunął spotkanie na pt 11:00. Ogarniesz to? Sara",
        "pt": "Olá, dia 12 ok. Mas o meyer acabou de mudar a reunião para sex 11:00. Consegues resolver? Sara",
        "tr": "Selam, 12si olur. Ama meyer toplantıyı cuma 11e aldı. Halledebilir misin? Sare",
    }),
    "club": ("two parents can drive; one asks whether siblings may come along; the coach asks for the kit to be back by Friday",
             "thank the two drivers, say we still need one more driver, siblings welcome if there is space in the cars, remind about kit by Friday", {
        "en": "Hi all, I can drive, 3 seats. Me too 2 seats. Can siblings come along? Coach: pls kit back by friday thx",
        "de": "Hallo zusammen, ich kann fahren, 3 Plätze. Ich auch, 2 Plätze. Dürfen Geschwister mit? Trainer: Trikots bitte bis Freitag zurück danke",
        "es": "Hola a todos, yo puedo llevar, 3 plazas. Yo también 2 plazas. Pueden venir los hermanos? Entrenador: equipaciones de vuelta el viernes porfa gracias",
        "fr": "Salut tout le monde, je peux conduire, 3 places. Moi aussi 2 places. Les frères et sœurs peuvent venir ? Coach : maillots retour vendredi svp merci",
        "it": "Ciao a tutti, io posso guidare, 3 posti. Anche io 2 posti. Possono venire i fratelli? Mister: maglie indietro entro venerdì grazie",
        "nl": "Hoi allemaal, ik kan rijden, 3 plekken. Ik ook 2 plekken. Mogen broertjes/zusjes mee? Trainer: shirts graag vrijdag terug thx",
        "pl": "Cześć wszystkim, ja mogę jechać, 3 miejsca. Ja też 2 miejsca. Mogą jechać rodzeństwo? Trener: stroje proszę do piątku dzięki",
        "pt": "Olá a todos, eu posso levar, 3 lugares. Eu também 2 lugares. Os irmãos podem ir? Treinador: equipamentos de volta até sexta obrigado",
        "tr": "Herkese selam, ben götürebilirim, 3 kişilik yer var. Ben de 2 kişilik. Kardeşler gelebilir mi? Antrenör: formalar cumaya kadar lütfen teşekkürler",
    }),
}

INSTRUCTIONS = {"simple": "Write it in simple {lang}; the other person is not a native speaker.", "plain": ""}


def main() -> None:
    earlier = {}
    for line in open(sys.argv[1]):
        r = json.loads(line)
        _, code, sid, iid, model = r["id"].split("|")
        if iid == "plain" and model == "claude":
            earlier[(sid, code)] = r["text"]
    for sid, (_, intent, replies) in REPLIES.items():
        for code, reply in replies.items():
            mine = earlier.get((sid, code))
            if not mine:
                continue
            for iid, ins in INSTRUCTIONS.items():
                lang = LANG_NAMES[code]
                prompt = ("Here is an email thread. First my message, then their reply.\n\n"
                          f"--- my message ---\n{mine}\n\n--- their reply ---\n{reply}\n\n"
                          f"Write my reply in {lang}: {intent}. " + ins.format(lang=lang)
                          + " Output only the message.")
                print(json.dumps({"id": f"thread|{code}|{sid}|{iid}", "lang": code, "scenario": "thread_" + sid,
                                  "instruction": iid, "prompt": prompt}, ensure_ascii=False))


if __name__ == "__main__":
    main()
