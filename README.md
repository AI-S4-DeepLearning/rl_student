# Reinforcement learning

(c) 2025 Hogeschool Utrecht  
Auteurs: David Isaacs Paternostro, Tijmen Muller (tijmen.muller@hu.nl)

- Studentnummer:
- Naam:
- Datum:

Werk onderstaande opdracht uit in Python. Lever een leesbaar verslag in een Jupyter Notebook op, maar codeer de benodigde functies in een losse module om het overzichtelijk te houden.


## Deel I: Model-based prediction & control

### Model-based prediction

Prediction gaat over het bepalen van de _value function_ van een MDP: we willen van elke state weten hoe goed deze is. Maar wat betekent 'goed' precies? Wat is een state in deze context? En wat doen we met deze kennis? Na deze opdracht ben je bekend met de basisconcepten, zoals het Markov Process, het Markov Reward Process en het Markov Decision Process en hun basiselementen, zoals states en transities.

#### Markov Chain

We beginnen bij de simpelste vorm: discrete tijd en een discreet aantal acties -- ook wel bekend als **Markov Chain**. Bekijk het college [Markov Decision Process](https://www.youtube.com/watch?v=lfHX2hHRMVQ) tot 13:00 voor meer informatie.

1. Teken een Markov Process (ook wel Markov Chain) van 4 states aan de hand van onderstaande state transition probability matrix $<S, P>$ met states $S$ en probabilities $P$. Er is geen specifieke _begin state_, maar er is wel een specifieke _end state_; maak visueel duidelijk welke dit is.

![State transition matrix](./img/probability_matrix.png "State transitions probability matrix")

#### Markov Reward Process

Om van bovenstaande Markov Process een **Markov Reward Process** (MRP) te maken, hoeven we alleen maar rewards toe te voegen. Bekijk het college [Markov Decision Process](https://www.youtube.com/watch?v=lfHX2hHRMVQ)  voor meer informatie.

2. Pas je Markov Process aan tot een Markov Reward Process. De states (van links naar rechts) hebben respectievelijk rewards -2, 0, 3 en -10. Interpreteer het als volgt: naar de state rainy toe gaan, geeft altijd een reward van -2, waar je ook vandaan komt.  
NB. In het college van David Silver wordt er soms vanuit gegaan dat de reward wordt toegekend bij het verlaten van een state; wij hanteren hier deze definitie dus niet.

#### Sampling

Een **sample** is een reeks transities vanaf een willekeurig gekozen begin state tot de end state. Dus je begint in state $s$ en loopt vervolgens een mogelijk pad door het MRP tot de end state. We beginnen voor het gemak met discount factor $\gamma = 1$. _Return_ $G$ geeft de gesommeerde gedisconteerde rewards; de formule voor $G$ is als volgt:

$$G_t\:=  \sum_{k=0}^{\infty} \gamma^{k}  R_{t+k+1}$$


3. Pak twee mogelijke samples van je MRP en leg uit wat de return $G_t$ was voor elke sample. 

#### Value function

De Bellman Expectation Equation is als volgt gedefinieerd (zie hoofdstuk 4.1 van Sutton & Barto):

$$V\left(s\right)\:=\:\mathbb{E}\left[G_t\:\mid S_t\:=\:s\right]$$

$$V\left(s\right)\:=\:\mathbb{E}\left[R_{t+1}+\gamma G_{t+1}\:\mid S_t\:=\:s\right]$$

$$V\left(s\right)\:=\:\mathbb{E}\left[R_{t+1}+\gamma v\left(S_{t+1}\right)\:\mid S_t\:=\:s\right]$$

4. Bepaal voor alle states wat de value is na 2 iteraties. De value voor alle states worden geinitialiseerd op 0. Gebruik hiervoor de Bellman expectation equation met $\gamma = 1$.

5. In werkelijkheid zien we vrijwel nooit een discount factor van $\gamma = 1$. Een discount factor van $\gamma = 0.9$ is wel veelvoorkomend. Noem twee mogelijke problemen als $\gamma = 1$.


### Model-based control

Control gaat om het verbeteren van de _policy_. Value iteration is een algoritme dat daar voor bedoeld is. Een policy $\pi$ is een functie van states naar actions. Dat wil zeggen: een policy ontvangt een state en geeft een action terug. We hadden tot nu toe nog geen acties in onze Markov Process, dus laten we deze stap nemen. We gaan nu over op de **Markov Decision Process** (MDP): een MDP is een Markov Reward Process, maar dan met acties.

We zien hieronder een eenvoudig MDP met 3 states. Vanuit de middelste state kan de agent kiezen naar links of naar rechts te gaan; in de rest van de states is er geen keuze. De rechter state is de _terminal state_, oftewel de end state. Het doel van een reinforcement learning agent is om de optimale policy te vinden gegeven een bepaald MDP. **Value iteration** is een vorm van _dynamic programming_, waar stapsgewijs de value function van de MDP wordt berekend -- het woord 'programming' staat hier niet voor het schrijven van code, maar voor het vinden van het optimale 'programma'. De value van een state wordt ook wel de _utility_ genoemd. Als we eenmaal alle _values_ hebben gevonden aan de hand van de optimale value function, kunnen we een _greedy policy_ toepassen die de verwachtte return $G_t$ maximaliseert. Het woord 'greedy' betekent in dit geval dat de agent altijd de actie kiest met de hoogste verwachtte return.

Lees hoofdstuk 4.4 van Sutton & Barto en bekijk het college [Planning by Dynamic Programming](https://www.youtube.com/watch?v=Nd1-UUMVfz4) voor meer informatie.

#### Value iteration

Gegeven de MDP in onderstaande figuur. De waardes bij de pijlen zijn de rewards die je krijgt voor het gaan naar de aangewezen state. De value voor alle states wordt geïnitialiseerd op 0. Neem een discount factor van $\gamma = 1$.

6. Bepaal de _value_ van elke state in onderstaande MDP door handmatig value iteration erop uit te voeren. Bepaal ook wanneer je stopt met itereren en beargumenteer deze keuze.

![Markov Decision Process](./img/mdp_3_states.png "Markov Decision Process met 3 states")


### Implementatie _value iteration_

Bij deze opdracht zijn een implementatie van onderstaande doolhof en een agent met een aantal policies gegeven. Eén van de policies, `ValueIterationPolicy`, is nog incompleet. De functie `__value_iteration()` moet nog geimplementeerd worden. Het _value iteration_ algoritme bepaalt de optimale policy gegeven een MDP. Om goed te begrijpen wat je kan en moet gebruiken om het algoritme te implementeren is enige studie van bestaande code nodig:

- Bestudeer de klasse `Maze`, een implementatie van onderstaande doolhof. Een agent kan op elk legaal veld in de doolhof staan en er zijn vier mogelijke acties: omhoog, omlaag, links en rechts. Als een agent tegen de buitenmuur aanloopt, dan blijft ze op dezelfde positie staan.  
   Zorg dat je de volgende vragen in een heldere en beknopte zin kan beantwoorden:
   - Wat is de representatie van een _state_ in de doolhof?
   - Hoeveel states heeft de doolhof?
   - Welke acties zijn beschikbaar, wat is het type van `actions` en `Maze.actions`?
   - Wat is de standaard _reward_ en hoe kunnen alternatieve waarden meegegeven worden?
   - Wat is `Maze.transitions` en waar is dit nuttig voor? 
   - Wat is het gevolg van een niet-deterministische (dus stochastische) omgeving?
   - `transitions`, `actions` en `get_next_state()` geven allemaal een vergelijkbaar resultaat, maar de verschillen zijn essentieel. Wat is het verschil tussen de drie?
   - De methode `step()` voert een stap in de omgeving uit; de methode geeft op basis van een state en een actie de volgende state. Waar gebruik je deze functie voor?
- Bestudeer de klasse `Agent`:
   - Wat is de default `Policy`?
   - Met welke functie kunnen we kijken wat onze agent doet in een gegeven `Maze`?
   - Beschrijf welke stappen er herhaaldelijk uitgevoerd worden in de functie van het vorige punt.
- Bestudeer de klasse `ValueIterationPolicy`:
   - Hoe wordt een actie gekozen door deze policy?
   - Wat toont `print(policy)`?
- Maak tenslotte een model-based agent aan in `main.py` en laat deze enkele keren door de doolhof bewegen. Wat is telkens de totale reward? Kan je de resultaten verklaren?

![Doolhof](./img/maze.png "Doolhof")

7. Implementeer value iteration in `ValueIterationPolicy`. Dit algoritme geeft de **optimale** policy terug voor een gegeven MDP.  
   Als je acties deterministisch zijn en $\gamma = 1$, dan kan je eenvoudig bepalen wat de utility van elke state zou moeten zijn (bijvoorbeeld: elke state die direct naar de beste _end state_ leidt, moet een waarde van 40 hebben). Met dit inzicht kan je testen of je algoritme goed convergeert.  
   Tip: initialiseer de value van alle states op 0 en kies delta klein, bijvoorbeeld $\Delta = 0.01$.

![Value iteration](./img/algo_value_iteration.png "Value iteration algoritme")
 
8. Beantwoord de volgende vragen in enkele alinea's:
   - Wat is het effect van `maze.prob_action_success` op de `value_function` en `policy`?
   - Wat is het effect van `policy.discount_factor` op de `value_function` en `policy`?



## Deel II: Model-free prediction & control

### Model-free prediction

De enige manier om erachter te komen hoe de wereld in elkaar zit is door deze wereld te ervaren. Als mens nemen onze observaties toe in de tijd, maken we fouten, doen we af en toe iets goed en krijgen daar dan mogelijk een beloning voor. Naarmate we ouder worden en de wereld beter leren kennen evolueert ons mentale model van die wereld. Deze vorm van ervaring opdoen noemen we _sampling_ in het vakgebied van reinforcement learning. We passen dit idee toe om zonder een gegeven model van de wereld tóch een _value function_ te krijgen.

#### Monte-Carlo policy evaluation

Bij Monte-Carlo policy evaluation gaan we _sampling_ toepassen in de omgeving op basis van een gegeven policy om de _value function_ te bepalen. Dit doen we door eerst een _simulation run_ te genereren op basis van die policy en alle state transities met de geobserveerde rewards op te slaan. We berekenen ten slotte de verwachte reward voor elke bezochte state. Door dit proces vaak te herhalen convergeren deze verwachte rewards naar de optimale value function. Lees paragraaf 5.1 van Sutton & Barto of bekijk het college van David Silver voor meer informatie.

![Monte-Carlo policy evaluation](./img/algo_mc_prediction.png "Monte-Carlo policy evaluation")

9. Beantwoord de volgende vragen en maak visualisaties:
   - Bepaal handmatig de optimale policy $\pi_{∗}$ (deze is eenvoudig visueel af te leiden) en gebruik deze voor de evaluatie. Start elke simulatie op de startpositie in de doolhof. Wat is de _value function_ na een oneindig aantal iteraties als discount $\gamma = 1$?   - En wat is de _value function_ na een oneindig aantal iteraties als discount $\gamma = 0.5$?
   - Als het goed is, kom je met deze policy tot een **onvolledige** _value function_. Waarom is dat het geval? Hoe kan je dat oplossen?
   - Stel, je maakt gebruik van **any**-visit Monte-Carlo prediction (in plaats van _first-visit_). Maakt dat een verschil voor het resultaat? Waarom (niet)?

#### Temporal difference learning

Temporal difference learning is een algoritme dat door middel van _dynamic programming_ een policy evalueert en de bijbehorende value function bepaalt. Het belangrijkste verschil met Monte-Carlo policy evaluation is dat er niet eerst een volledige simulation run wordt gegenereerd, maar dat de expected rewards _on the go_ (dus _tijdens_ de run) worden bepaald. Lees paragraaf 6.1 van Sutton & Barto of bekijk het college van David Silver voor meer informatie.

![Temporal difference learning](./img/algo_td-learning.png "Temporal difference learning")


10. Beantwoord de volgende vragen:
   - In de pseudocode van temporal difference learning hierboven worden alle values een willekeurige waarde toegewezen, behalve de _terminal states_ -- deze worden geïnitialiseerd op 0. Bij Monte-Carlo policy evaluation was deze uitzondering niet nodig. Waarom niet?
   - Noem een voordeel en een nadeel van dit algoritme ten opzichte van het Monte-Carlo algoritme.


### Model-free control

We beginnen aan de laatste noodzakelijke stap voor reinforcement learning: _model free control_. Het grootste verschil is dat we niet meer hoeven te weten wat de volgende state is. In plaats daarvan slaan we ergens op wat de resultaten tot dusver waren toen we in state $s$ waren en actie $a$ namen: welke reward was het resultaat? Lees voor meer informatie hoofdstuk 3.5 van Sutton & Barto.

![On-policy Monte-Carlo control](./img/algo_mc_control.png "On-policy Monte-Carlo control")

Een eerste oplossing is om weer gebruik te maken van Monte-Carlo simulatie. Lees hoofdstuk 5.4 van Sutton & Barto of bekijk het college 'Model Free Control' van David Silver voor meer informatie.

11. Beantwoord de volgende vragen:
    - Leg in eigen woorden uit wat een Q-function is.
    - Beargumenteer waarom we bij model-free control geen gebruik kunnen maken van een value function.
    - Leg in eigen woorden uit wat 'on-policy' in de naam van het algoritme betekent.
    - Dit algoritme retourneert een stochastische policy. Leg uit of dit een voor- of een nadeel is voor de agent in onze doolhof.


### Implementatie Q-learning

Bij de implementatie van _value iteration_ had de agent toegang tot het model van de omgeving (de `Maze`), maar bij Q-learning ontzeggen we de agent alle kennis over deze omgeving. Door in de omgeving te bewegen en de feedback op de genomen acties te ervaren zal de agent correct gedrag moeten leren.

Q-learning is het bekendste algoritme binnen reinforcement learning en het fundament voor de toepassing ervan op echte problemen. Het algoritme staat ook wel bekend onder de naam 'SARSAMAX'. In de praktijk werkt het echter beter dan SARSA en bovendien is het bewezen te convergeren naar de optimale policy (Watkins, 1989).

NB. Dit is een complexe programmeeropdracht, waarbij het debuggen van de code soms lastig kan zijn, omdat je agent niet het gewenste gedrag leert, maar je géén foutmeldingen krijgt die je op weg kunnen helpen. Je moet gebruik maken van de uitwerkingen van de vorige vragen om de gewenste stappen van je algoritme te bepalen. Zorg daarnaast voor een duidelijke toelichting op je code én de gevonden resultaten: presenteer het functioneren van je agent op een inzichtelijke manier, bijvoorbeeld met visualisaties en uitleg in een (Jupyter) notebook.

12. Implementeer Q-learning door de klassen `QLearningAgent`, `EpsilonGreedyPolicy` en `QTablePolicy` compleet te maken.  
Controleer je uitwerking door control uit te voeren met $\gamma = 1$ en $\gamma = 0.9$. Visualiseer de uitkomsten en verklaar het resultaat.

![Q-learning](./img/algo_q-learning.png "Q-learning")
