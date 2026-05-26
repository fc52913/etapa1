module Lib where
import GHC.Base (build)

{-
Função auxiliar que retira n membros de uma lista
Exemplo: removeN 3 [1,2,3,4,5] == [4,5]
-}
removeN :: Int -> [a] -> [a]
removeN _ [] = []
removeN 0 lst = lst
removeN n (x:xs) = removeN (n-1) xs

{-
Divide uma lista em gtupos de tamanho n.
Exemplo: chunksOf 2 [1,2,3,4,5] == [[1,2],[3,4],[5]]
-}
chunksOf :: Int -> [a] -> [[a]]
chunksOf n lst 
    | length lst >= n = [(take n lst)] ++ chunksOf n (removeN n lst)
    | length lst == 0 = []
    | otherwise = [lst]

{-
Função de ativação sigmoid.
Exemplo: sigmoid 0 == 0.5
-}
sigmoid :: Double -> Double
sigmoid x = 1/(1 + (exp (-x)))

{-
Derivada da sigmoid (em termos da saída, não da entrada).
Exemplo: sigmoid´ 0.5 == 0.25
-}
sigmoidDerivative :: Double -> Double
sigmoidDerivative x = x * (1-x)

{-
Transpõeuma matriz (troca linhas por colunas).
Exemplo: transpose [[1,2],[3,4],[5,6]] == [[1,3,5],[2,4,6]]
-}
transpose :: [[a]] -> [[a]]
transpose [] = []
transpose ([]:_) = []
transpose x = (map head x) : transpose (map tail x)

{-
Multiplica uma matriz por um vetor: y[i] = sum(W[i][j] * x[j]).
A matriz deverá ter o mesmo número de colunas que o vector!
Exemplo: multMatrix [[1,0],[0,1]] [3,4] == [3,4]
         multMatrix [[],[]] [] == [0,0]
-}

multMatrix :: [[Double]] -> [Double] -> [Double]
multMatrix [] _ = []
multMatrix (x:xs) y = sum(zipWith (*) x y) : multMatrix xs y

{-
Soma ponto-a-ponto de dois vetores.
Os vectores deverão ter a mesma dimensão!
Exemplo: somaVectorial [1,2] [3,4] == [4,6]
-}
somaVectorial :: [Double] -> [Double] -> [Double]
somaVectorial x y = zipWith (+) x y


-- ETAPA 2 DO PROJETO

{- 
Não quero alterar as funções da primeira etapa para receberem Neuron ao envez
de [Double], por isso não vou implementar Neuron como type...
Deixo-o aqui só para eu ver a minha solução, ainda que as correções automáticas
ignorem a minha criatividade enquanto ser humano -.-
data Neuron = Neuron {pesos :: [Double]}

data Layer = Layer {neurons :: [Neuron], bias :: [Double]}
-}

data Layer = Layer {neurons :: [[Double]], bias :: [Double]}

type Network = [Layer]

{-
Constroi uma rede neuronal
buildNetwork size layers weights
Exemplo: length (buildNetwork 2 [4,1] (repeat 0.1)) == 2

Para uma rede com entrada de tamanho 2 e camadas [4, 1]:
• Camada 1: matriz 4 × 2 (4 neurónios, 2 entradas cada) + bias de tamanho 4
• Camada 2: matriz 1 × 4 (1 neurónio, 4 entradas) + bias de tamanho

Quando a lista de camadas ficar vazia, retorna [] e para a recursão
-}
buildNetwork :: Int -> [Int] -> [Double] -> Network
buildNetwork _ [] _ = []
buildNetwork size (neuronios:camadas) weights = 
    let total = (size * neuronios) + neuronios
        (layerVals, otherWeights) = splitAt total weights
        (pesos, biases) = splitAt (neuronios * size) layerVals 
        newLayer = Layer {neurons = chunksOf size pesos, bias = biases}
    in newLayer : buildNetwork neuronios camadas otherWeights

{-
Diferença entre previsão e alvo (por elemento).
Exemplo: outputError [0.9] [1.0] == [-0.1]
-}
outputError :: [Double] -> [Double] -> [Double]
outputError x y = zipWith (-) x y
{-
Erro quadrático médio entre previsão e alvo.
Exemplo: mse [1.0] [0.0] == 1.0
mseP(ô) = 1/n (sum(i->n) (ô[i] - o[i])^2) ->
    -> mseP(x) = 1/n (sum(i->n) mse(x))
-}
mse :: [Double] -> [Double] -> Double
mse x y = sum (map (^2) (outputError x y)) / fromIntegral (length x)


{-
MSE médio sobre um conjunto de previsões.
[mseP(ô) = 1/n (sum(i->n) (ô[i] - o[i])^2) ->
    -> mseP(x) = 1/n (sum(i->n) mse(x))]
-}
msePredictions :: [[Double]] -> [[Double]] -> Double
msePredictions x y = sum (zipWith mse x y) / fromIntegral (length x)

{-
Uma pequena tentativa inicial de pôr isto a funcionar...
Não é preciso nada disto, toni!!!! Posso fazer tudo na mesma função.

forwardPass1 :: [Double] -> Layer -> [Double]
forwardPass1 ent (Layer neur biases) = map sigmoid (somaVectorial (multMatrix neur ent) biases) 
-}


forwardPass :: [Double] -> Network -> [[Double]]
forwardPass ent [] = [ent] 
forwardPass ent (x:xs) = ent : forwardPass (novaEntrada ent x) xs
    where
        novaEntrada en (Layer neur biases) = map sigmoid (somaVectorial (multMatrix neur en) biases) 


{-
Mais uma vez, posso pôr tudo na mesma função com um bloco where
Bora toni!

backPass :: Double -> Network -> [[Double]] -> [Double] -> Network
backPass _ [] _ _ = []
backPass _ _ [] _ = error "Erro: #(ativações) < #(rede)" 
backPass rate (Layer pesos biases : restoRede) (ativacoes : restoAtivacoes) deltas = 
    let
        newBias = zipWith (-) biases (map (rate *) deltas) 
        newPesos = zipWith (\line delta -> zipWith (-) line (map ((delta*rate) *) ativacoes)) pesos deltas
        newDeltas = zipWith (*) (multMatrix (transpose pesos) deltas) (map sigmoidDerivative ativacoes)
    in (Layer newPesos newBias): backPass rate restoRede restoAtivacoes newDeltas-}

{-
Executa um passo de backpropagation dado uma taxa de
aprendizagem, o input e o output esperado para um
exemplo concreto.
-}
backPropagation :: Double -> [Double] -> [Double] -> Network -> Network
backPropagation rate entry target network = 
    let 
        activations = forwardPass entry network
        predict = last activations
        deltaExit = outputError predict target
    in reverse (backPass rate (reverse network) (reverse (init activations)) deltaExit)
    where
        backPass _ [] _ _ = []
        backPass _ _ [] _ = error "Erro: #(ativações) < #(rede)"
        backPass r (Layer pesos biases : restoRede) (ativacoes : restoAtivacoes) deltas = 
            let
            newBias = zipWith (-) biases (map (r *) deltas) 
            newPesos = zipWith (\line delta -> zipWith (-) line (map ((delta*r) *) ativacoes)) pesos deltas
            newDeltas = zipWith (*) (multMatrix (transpose pesos) deltas) (map sigmoidDerivative ativacoes)
            in (Layer newPesos newBias): backPass r restoRede restoAtivacoes newDeltas


{-
Treina a rede durante n iterações, com uma taxa
de aprendizagem e percorrendo os exemplos ciclicamente.
Exemplo: length (training 10 0.1 ([[0,0]], [[0]]) redeOrigem) > 0
-}
training :: Int -> Double -> ([[Double]], [[Double]]) -> Network -> Network
training iters lrate (ins, trgs) redeOrigem = 
    let dados = cycle (zip ins trgs)
        amostra = take iters dados
    in foldl (\redeAtual (entr, esp) -> backPropagation lrate entr esp redeAtual) redeOrigem amostra