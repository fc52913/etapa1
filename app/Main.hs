module Main (main) where

import Lib

main :: IO ()
main = do
    let k = chunksOf 2 [1,2,3,4,5]
    print k
