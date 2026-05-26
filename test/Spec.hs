import Test.QuickCheck
import TestProps

main :: IO ()
main = do
    putStrLn "»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»»"
    putStrLn "A iniciar Test Suite (QuickCheck)..."
    putStrLn "««««««««««««««««««««««««««««««««««««««««"
    
    putStrLn "\nTestando prop_estrutura_constante:"
    quickCheck prop_estrutura_constante
    
    putStrLn "\nTestando prop_tamanho_output:"
    quickCheck prop_tamanho_output
    
    putStrLn "\nTestando prop_tamanho_forward_pass:"
    quickCheck prop_tamanho_forward_pass
    
    putStrLn "\nTestes concluidos."