module Main (main) where

import Lib
import TestProps (prop_estrutura_constante, prop_tamanho_output, prop_tamanho_forward_pass)
import System.Environment (getArgs)
import System.IO (hFlush, stdout)
import Test.QuickCheck (quickCheck)
import Text.Printf (printf)
import Data.List (intercalate)

entradasXor :: [[Double]]
entradasXor = [[0,0], [0,1], [1,0], [1,1]]

alvosXor :: [[Double]]
alvosXor = [[0], [1], [1], [0]]

{- 
Rede inicial para o XOR: 2 entradas -> 4 ocultos -> 1 saída
Usamos um ciclo de pesos variados para quebrar a simetria inicial dos 
neurónios (evitando que repitam o mesmo erro).
-}
redeXor :: Network
redeXor = buildNetwork 2 [4, 1] (cycle [0.1, -0.2, 0.3, -0.4, 0.5, -0.1, 0.2, -0.3, 0.4, -0.5])

{-
Ponto de entrada principal do programa.
Lê os argumentos da linha de comandos e redireciona para o modo correto.
Exemplo (no terminal): ./projecto --train pesos.txt
-}
main :: IO ()
main = do
    args <- getArgs
    case args of
        ["--train", fich]   -> trainMode fich
        ["--predict", fich] -> predictMode fich
        ["--test"]          -> testMode
        _                   -> putStrLn "Erro: Usa ./projecto --train <ficheiro> | --predict <ficheiro> | --test"


{-
Modo Treino: executa 100 000 iterações, grava num ficheiro e imprime os resultados finais.
Exemplo: trainMode "pesos.txt"
-}
trainMode :: FilePath -> IO ()
trainMode fich = do
    let iters = 100000
        rate = 0.5
    
    let redeFinal = training iters rate (entradasXor, alvosXor) redeXor
    
    -- Guardar a estrutura da rede no ficheiro
    writeFile fich (show redeFinal)
    putStrLn $ "Pesos guardados em " ++ fich

    -- Calcular resultados finais com a rede treinada
    let prevs = map (\ent -> last (forwardPass ent redeFinal)) entradasXor
        erro = msePredictions alvosXor prevs

    -- Formatar para o estilo pedido no enunciado: [([0.00016], [0.00000]), ...]
    let formataPar p t = "([ " ++ printf "%.5f" (head p) ++ "], [" ++ printf "%.5f" (head t) ++ "])"
        pares = zipWith formataPar prevs alvosXor
    
    putStrLn $ "[" ++ intercalate ", " pares ++ "]"
    putStrLn $ "MSE: " ++ show erro


{-
Modo Predict: carrega pesos de um ficheiro e recebe 2 inputs para fazer previsao.
Exemplo: predictMode "pesos.txt"
-}
predictMode :: FilePath -> IO ()
predictMode fich = do
    dados <- readFile fich
    let redeLida = read dados :: Network
    
    putStr "Input 1: "
    hFlush stdout
    ent1 <- readLn :: IO Double
    
    putStr "Input 2: "
    hFlush stdout
    ent2 <- readLn :: IO Double

    let ativacoes = forwardPass [ent1, ent2] redeLida
        prev = last ativacoes
        prevArredondada = map round prev :: [Int]
        
    putStrLn $ "Output: " ++ show prevArredondada


{-
Modo Test: Executa os três testes de QuickCheck definidos para a nossa rede.
Exemplo: testMode
-}
testMode :: IO ()
testMode = do
    putStrLn "A correr testes QuickCheck..."
    quickCheck prop_estrutura_constante
    quickCheck prop_tamanho_output
    quickCheck prop_tamanho_forward_pass