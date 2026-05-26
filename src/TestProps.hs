module TestProps (
    geraDadosRede,
    prop_estrutura_constante,
    prop_tamanho_output,
    prop_tamanho_forward_pass
) where

import Lib
import Test.QuickCheck

{-
Gerador dinâmico: Cria uma rede aleatória juntamente com 
um input e um target compatíveis com as suas dimensões.
Exemplo: generate geraDadosRede
-}
geraDadosRede :: Gen (Network, [Double], [Double])
geraDadosRede = do
    tamEnt <- choose (1, 5)
    tamSaida <- choose (1, 5)
    tamOculta <- choose (1, 5)
    
    let totalPesos = (tamEnt * tamOculta + tamOculta) + (tamOculta * tamSaida + tamSaida)
    pesos <- vectorOf totalPesos (choose (-1.0, 1.0))
    let rede = buildNetwork tamEnt [tamOculta, tamSaida] pesos
    
    ent <- vectorOf tamEnt (choose (-1.0, 1.0))
    alvo <- vectorOf tamSaida (choose (-1.0, 1.0))
    
    return (rede, ent, alvo)

{-
Propriedade Obrigatória 1: 
Após um passo de backpropagation, a rede deve ter exatamente a mesma 
estrutura (camadas, neurónios por camada, e pesos por neurónio).
-}
prop_estrutura_constante :: Property
prop_estrutura_constante = forAll geraDadosRede $ \(rede, ent, alvo) ->
    let novaRede = backPropagation 0.1 ent alvo rede
        mesmasCamadas = length rede == length novaRede
        mesmosNeur = map (\(Layer n _) -> length n) rede == map (\(Layer n _) -> length n) novaRede
        mesmosPesos = map (\(Layer n _) -> map length n) rede == map (\(Layer n _) -> map length n) novaRede
        mesmosBiases = map (\(Layer _ b) -> length b) rede == map (\(Layer _ b) -> length b) novaRede
    in mesmasCamadas && mesmosNeur && mesmosPesos && mesmosBiases

{-
Propriedade 2: 
O tamanho do array final gerado pela previsão (último elemento do forwardPass) 
deve ser exatamente igual ao número de neurónios da camada de saída.
-}
prop_tamanho_output :: Property
prop_tamanho_output = forAll geraDadosRede $ \(rede, ent, _) ->
    let ativacoes = forwardPass ent rede
        tamSaida = length (bias (last rede))
    in length (last ativacoes) == tamSaida

{-
Propriedade 3:
O forwardPass deve devolver uma lista de ativações que inclui o input inicial 
mais uma lista de saída por cada camada da rede. 
Logo, tamanho(output) == tamanho(rede) + 1.
-}
prop_tamanho_forward_pass :: Property
prop_tamanho_forward_pass = forAll geraDadosRede $ \(rede, ent, _) ->
    let ativacoes = forwardPass ent rede
    in length ativacoes == length rede + 1