from pickle import TRUE
import random
import numpy as np
from typing import List, Tuple, Dict
from connect4.utils import get_pts, get_valid_actions, Integer
from time import time


class AIPlayer:
    def __init__(self, player_number: int, time: int):
        """
        :param player_number: Current player number
        :param time: Time per move (seconds)
        """
        self.player_number = player_number
        self.type = 'ai'
        self.player_string = 'Player {}:ai'.format(player_number)
        self.time = time
        #if ( time <= 5):
        #   self.depth = 2
        #elif ( time <= 10):
        #   self.depth = 2
        #else:
        #   self.depth = 3
        self.depth = 2
        self.move_number = 0
        self.weight = []

    def next_board(self, state: Tuple[np.array, Dict[int, Integer]], column: int, is_popout: bool , player_num: int)-> Tuple[np.array, Dict[int, Integer]]:
        old_board,old_num_popouts = state
        board=np.copy(old_board)
        
        a = old_num_popouts[1].get_int();
        b = old_num_popouts[2].get_int();
        num_popouts={}
        num_popouts[1] = Integer(a)
        num_popouts[2] = Integer(b)

        if (is_popout == False):
            for row in range(board.shape[0] - 1, -1, -1):
                if board[row, column] == 0:
                    board[row, column] = player_num
                    return (board,num_popouts)
                    
        else:
            
            for r in range(board.shape[0] - 1, 0, -1):
                board[r, column] = board[r - 1, column]
                if(board[r,column]==0):
                    break
            board[0, column] = 0
            num_popouts[player_num].decrement()
            # print(old_board)
            # print(board)
            return (board,num_popouts)
        
    def cutoff_test(self, state: Tuple[np.array, Dict[int, Integer]], depth: int, player: int):
            
            if ( len(get_valid_actions(player,state)) == 0) :
                    return True
            if (depth > self.depth ):
                    return True
            return False
    def set_weight(self,state: Tuple[np.array, Dict[int, Integer]])->None:
            board,pop = state
            r,c=board.shape
            c= c//2 +1
            step=0.2/(c-1)
            for col in range(2*c):
                if col>=c:
                    d=2*c-1-col
                else:
                    d=col
                self.weight.insert(col, 1+step*d)
            return   
    def eval_fn(self, state: Tuple[np.array, Dict[int, Integer]] , player:int , player2:int, parent_action):
            board,pop = state
            col,b = parent_action
            div = self.weight[col]
            return div*(get_pts(player ,board) - get_pts(player2 ,board))
            
    def get_intelligent_move(self, state: Tuple[np.array, Dict[int, Integer]]) -> Tuple[int, bool]:
            
            
            def max_value(state: Tuple[np.array, Dict[int, Integer]], alpha: int, beta: int, depth: int ,parent_action):
                # print("depth_max")
                # print(depth)
                board,pop = state
                
                if (self.cutoff_test(state, depth ,player) == True):
                    return self.eval_fn(state, player , player2, parent_action )
                
                v = -np.inf
                list = get_valid_actions(player,state)
                for a in list:
                    col,b = a
                    v = max(v, min_value(self.next_board(state, col , b, player), alpha, beta, depth + 1,a))
                    if v >= beta:
                        return v
                    alpha = max(alpha, v)
                return v

            def min_value(state: Tuple[np.array, Dict[int, Integer]], alpha: int, beta: int, depth: int, parent_action):
                # print("depth_min")
                # print(depth)
                board,pop = state
                
                if (self.cutoff_test(state, depth ,player2) == True):
                    return self.eval_fn(state, player , player2, parent_action )
                
                v = np.inf
                list = get_valid_actions(player2,state)
                for a in list:
                    col,b = a
                    v = min(v, max_value(self.next_board(state, col , b, player2), alpha, beta, depth + 1,a))
                    if v <= alpha:
                        return v
                    beta = min(beta, v)
                return v

            # Body of alpha_beta_cutoff_search starts here:
            # The default test cuts off at depth d or at a terminal state
            self.move_number += 1
            player = self.player_number
            if( player == 2):
                    player2 = 1
            else:
                    player2 = 2 
            
            #if( self.move_number == 1):

            best_score = -np.inf
            beta = np.inf
            best_action = None
            board,pop = state
            self.set_weight(state)
            # print(board)
            list = get_valid_actions(player,state)
            for a in list:
                col,b = a
                v = min_value(self.next_board( state, col , b , player), best_score, beta, 1,a)
                print(v)
                if v > best_score:
                    best_score = v
                    best_action = a
            return best_action
            
    
    def get_expectimax_move(self, state: Tuple[np.array, Dict[int, Integer]]) -> Tuple[int, bool]:
            
            
            start=time()
            def max_value(state,depth,parent_action):
                
                board,num_popouts=state
                actions=get_valid_actions(self.player_number,state)
                if(len(actions)==0 or depth > self.depth):
                    x = self.eval_fn(state, player , player2 ,parent_action)
                    return x

                v = -np.inf
                for a in actions:
                    #if (time() - start < 0.2*self.time):
                    #    return np.inf
                    col,b = a
                    res_state = self.next_board( state, col , b , self.player_number)
                    val = chance_node(res_state,depth+1 ,a)
                    #if(val == np.inf):
                    #        return np.inf
                    v = max(v,val)
                return v

            def chance_node(state,depth , parent_action):
                board,num_popouts=state
                sum_chances = 0
                chances = get_valid_actions(3-self.player_number,state)
                num_chances = len(chances)
                if(num_chances==0 or depth > self.depth ):
                    x = self.eval_fn(state, player , player2 ,parent_action)
                    return x
                
                for chance in chances:
                    #if (time() - start < 0.2*self.time):
                    #    return np.inf
                    col,b = chance
                    next_state = self.next_board(state, col , b , 3-self.player_number)
                    val = max_value(next_state,depth+1 , a)
                    #if(val == np.inf):
                    #    return np.inf
                    
                    sum_chances +=  val
                return sum_chances / num_chances
            
            self.move_number += 1
            player=self.player_number
            player2=3-player

            
            self.set_weight(state)
            best_score = -np.inf
            best_action = None
            list = get_valid_actions(self.player_number , state)
            
                
            for a in list:
                col,b = a
                res_state = self.next_board( state, col , b , self.player_number)
                val = chance_node( res_state , 1 , a)
                
                if val > best_score:
                    best_score = val
                    best_action = a
                    
            return best_action
        