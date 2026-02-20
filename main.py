import requests
import time
import json
from pathlib import Path
import os
import sys
import pandas as pd
import numpy as np
from sklearn.model_selection import train_test_split
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score

#create the files that it saves to if they don't already exist

path = Path("MatchHistories.json")
if not os.path.exists(path) or os.stat(path).st_size == 0:
    with open(path, "w") as file:
        json.dump({}, file)

path = Path("matchesList.json")
if not os.path.exists(path) or os.stat(path).st_size == 0:
    with open(path, "w") as file:
        json.dump({}, file)

path = Path("challengerPlayersPuuids.json")
if not os.path.exists(path) or os.stat(path).st_size == 0:
    with open(path, "w") as file:
        json.dump({}, file)

#The scraper class fetches match data from the challenger players
class Scraper:
    RiotAPIKey = "" #add api key here
    headers = {"X-Riot-Token": RiotAPIKey}

    #endpoints
    challengerLeagueEndpoint = "https://na1.api.riotgames.com/lol/league/v4/challengerleagues/by-queue/RANKED_SOLO_5x5"
    getGamesByPuuidEndpointStart = "https://americas.api.riotgames.com/lol/match/v5/matches/by-puuid/"
    getGamesByPuuidEndpointEnd = "/ids?queue=420&start=0&count=10"
    getMatchByMatchIdEndpoint = "https://americas.api.riotgames.com/lol/match/v5/matches/"

    
    def __init__(self):
        print("Initialized scraper")

    #fetches the challenger players puuids
    def getChallengerPlayers(self):
        response = requests.get(self.challengerLeagueEndpoint, headers=self.headers)
        if response.status_code == 429:
            timetosleep = int(response.headers.get("Retry-After", 10))
            print(f"Rate limited for {timetosleep} seconds, finding the challenger players after waiting.")
            time.sleep(timetosleep)
            response = requests.get(endpoint, headers=self.headers)
            
        with open("challengerPlayersPuuids.json", 'w') as file:
            json.dump(response.json(), file, indent=4)
        return response

    #fetches the matches from each puuid
    def getAllGamesInListOfPuuids(self, listOfPuuids):
        with open("matchesList.json", 'r') as file:
            matchList = json.load(file)
            
        for puuid in listOfPuuids:
            if not puuid in matchList:
                
                endpoint = self.getGamesByPuuidEndpointStart + puuid + self.getGamesByPuuidEndpointEnd
                response = requests.get(endpoint, headers=self.headers)
                if response.status_code == 429:
                    with open("matchesList.json", "w") as file:
                        json.dump(matchList, file, indent=4)
                    timetosleep = int(response.headers.get("Retry-After", 10))
                    print(f"Rate limited for {timetosleep} seconds, finding next player's matches after waiting.")
                    time.sleep(timetosleep)
                    response = requests.get(endpoint, headers=self.headers)

                matchList[puuid] = response.json()
                
        
        return matchList

    #fetches the games from a file instead of the API
    def getMatchListByPuuidFromFile(self):
        with open("matchesList.json", 'r') as file:
            matchList = json.load(file)

        return matchList

    #fetches the champions selected on each team, as well as the victor of the match
    def getChampsAndVictorFromMatchId(self, matchId):
        blueChamps = []
        redChamps = []
        victor = ""
        endpoint = self.getMatchByMatchIdEndpoint + matchId
        response = requests.get(endpoint, headers=self.headers)
        if response.status_code == 429:
            timetosleep = int(response.headers.get("Retry-After", 10))
            print("\n")
            for i in range(timetosleep):
                print(f"\rRate limited for {timetosleep} seconds, searching match after rate limiting is over.", end="", flush=True)
                time.sleep(1)
                response = requests.get(endpoint, headers=self.headers)
                timetosleep -= 1
        elif response.status_code >= 400:
            print(f"\nError {response} on {matchId}\n")

        response = response.json()
        if "info" in response.keys():
            info = response["info"]
        else:
            return {}

        if len(info["teams"]) == 2:

            team0Won = info["teams"][0]["win"]
            if team0Won:
                victor = "BLUE"
            else:
                victor = "RED"

            participants = info["participants"]
            blueChamps = [participant["championId"] for participant in participants if participant["teamId"] == 100]
            redChamps = [participant["championId"] for participant in participants if participant["teamId"] == 200]        

            data = {}
            data["victor"] = victor
            data["blueChamps"] = blueChamps
            data["redChamps"] = redChamps

            return data
        
        return {}

    #writes the champs and victors out to a file
    def writeChampsAndVictorsToFile(self, listOfMatchesByPuuid):
        jsonOutputDict = {}
        
        with open("MatchHistories.json", "r") as file:
            jsonOutputDict = json.load(file)
        i = 0
        for puuid in listOfMatchesByPuuid:  
            for matchId in listOfMatchesByPuuid[puuid]:
                if matchId not in jsonOutputDict:
                    data = self.getChampsAndVictorFromMatchId(matchId)
                    if len(data) > 0:
                        jsonOutputDict[matchId] = data
                        print(f"\rProgress: {i+1}/2010 matches collected...", end="", flush=True)
                    else:
                        print(f"Couldn't process data for {matchId}")
                i += 1
            with open("MatchHistories.json", "w") as file:
                json.dump(jsonOutputDict, file, indent=4)

        return jsonOutputDict


#the predictor class takes the formatted data from scraper and makes predictions
#on who will win a new game 
class Predictor:
    
    #initialize champion map
    def __init__(self):
        print("Predictor initialized")
        versionUrl = "https://ddragon.leagueoflegends.com/api/versions.json"
        latest = requests.get(versionUrl).json()[0]

        url = f"https://ddragon.leagueoflegends.com/cdn/{latest}/data/en_US/champion.json"
        self.data = requests.get(url).json()["data"]

    #champion to champion id map getter
    def getChampMapFromDataDragon(self):
        name_to_id = {name.lower(): int(info['key']) for name, info in self.data.items()}
        return name_to_id

    #format the data from scraper into a one hot encoding matrix so the model
    #can properly read it
    def createOneHotEncodingMatrix(self, formattedMatchData):
        features = []
        labels = []
        champMap = self.getChampMapFromDataDragon()
        uniques = sorted(champMap.values())
        idToIndex = {rawId: i for i, rawId in enumerate(uniques)}
        numChamps = len(uniques)

        for match in formattedMatchData:
            row = np.zeros(numChamps)
            
            for champ in formattedMatchData[match]["blueChamps"]:
                row[idToIndex[champ]] = 1

            for champ in formattedMatchData[match]["redChamps"]:
                row[idToIndex[champ]] = -1

            features.append(row)
            labels.append(formattedMatchData[match]["victor"]) #maybe need to fix this to output 1 or 0
        return np.array(features), np.array(labels)

    #creates and trains the model based on the one hot encoding matrix
    def trainMLOnHotEncodingMatrix(self, X, y):
        X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

        model = LogisticRegression()
        model.fit(X_train, y_train)

        #predictions = model.predict(X_test)
        #print(f"Draft prediction accuracy: {accuracy_score(y_test, predictions) * 100:.2f}%")

        return model

    #predicts the outcome of a match based on the blue champion names and red champion names
    def predict(self, blueNames, redNames, model):
        champMap = self.getChampMapFromDataDragon()
        uniques = sorted(champMap.values())
        idToIndex = {rawId: i for i, rawId in enumerate(uniques)}
        numChamps = len(uniques)

        numFeatures = len(idToIndex)
        inputVector = np.zeros(numFeatures)
            
        for champ in blueNames:
            rawId = champMap[champ]
            inputVector[idToIndex[rawId]] = 1

        for champ in redNames:
            rawId = champMap[champ]
            inputVector[idToIndex[rawId]] = -1

        inputVector = inputVector.reshape(1, -1)

        probabilities = model.predict_proba(inputVector)[0]
        blueWinChance = probabilities[1]

        return blueWinChance

    def seeOpChampions(self, model):

        nameToId = self.getChampMapFromDataDragon()
        idToName = dict(zip(nameToId.values(), nameToId.keys()))
        
        uniques = sorted(nameToId.values())
        
        weights = pd.DataFrame({
            'Champion': [idToName[cid] for cid in uniques],
            'Impact': model.coef_[0]
        })

        #print(weights.sort_values(by='Impact', ascending=False).head(10))
        return weights
        

def main():
    scraper = Scraper()
    predictor = Predictor()
    # GET DATA FIRST AND LOAD IT INTO THE FILES (2010 matches total)
    #responseJson = scraper.getChallengerPlayers().json()
    #entries = responseJson["entries"]
    #puuids = [entry["puuid"] for entry in entries]
    #allMatches = scraper.getAllGamesInListOfPuuids(puuids)
    
    # USE DATA FROM SCRAPER BY LOADING FROM FILES INSTEAD OF REPEATED API CALLS
    allMatches = scraper.getMatchListByPuuidFromFile()

    #for i in range(0, 9):
    formattedMatchData = scraper.writeChampsAndVictorsToFile(allMatches)

    X, y = predictor.createOneHotEncodingMatrix(formattedMatchData)
    model = predictor.trainMLOnHotEncodingMatrix(X, y)
    blueTeam = ["trundle", "reksai", "xerath", "aphelios", "tahmkench"]
    redTeam = ["yasuo", "zed", "malzahar", "corki", "bard"]
    blueWinPercent = predictor.predict(blueTeam, redTeam, model)
    print(f"Blue's chance to win: {blueWinPercent * 100:.2f}%")

    weights = predictor.seeOpChampions(model)
    sortedWeights = weights.sort_values(by='Impact', ascending=False)
    #print(sortedWeights.to_string())
    #print("--------------")

    blueList = []
    redList = []

    #loop through the sorted weights to determine chapmion ranking
    for i in range(0, len(sortedWeights['Champion'])):
        row = sortedWeights.iloc[i]
        champ = row["Champion"]
        impact = row["Impact"]
        if(champ in blueTeam):
            blueList.append([i, row])
        if(champ in redTeam):
            redList.append([i, row])
        #print(f"{i}: {champ}: {impact * 100:.2f}% impact")

    print("----BLUE----")
    for row in blueList:
        champ = row[1]["Champion"]
        impact = row[1]["Impact"]
        print(f"{row[0]}: {champ}: {impact * 100:.2f}% impact")

    print("\n----RED----")
    for row in redList:
        champ = row[1]["Champion"]
        impact = row[1]["Impact"]
        print(f"{row[0]}: {champ}: {impact * 100:.2f}% impact")
    
main()
