from agent.Base_Agent import Base_Agent
from math_ops.Math_Ops import Math_Ops as M
import math
import numpy as np

from strategy.Assignment import role_assignment 
from strategy.Strategy import Strategy 

from formation.Formation import GenerateBasicFormation


class Agent(Base_Agent):
    def __init__(self, host:str, agent_port:int, monitor_port:int, unum:int,
                 team_name:str, enable_log, enable_draw, wait_for_server=True, is_fat_proxy=False) -> None:
        
        # Store unum as an instance attribute
        self.unum = unum
        
        # define robot type
        robot_type = (0,1,1,1,2,3,3,3,4,4,4)[self.unum-1]

        # Initialize base agent
        # Args: Server IP, Agent Port, Monitor Port, Uniform No., Robot Type, Team Name, Enable Log, Enable Draw, play mode correction, Wait for Server, Hear Callback
        super().__init__(host, agent_port, monitor_port, self.unum, robot_type, team_name, enable_log, enable_draw, True, wait_for_server, None)

        self.enable_draw = enable_draw
        self.state = 0  # 0-Normal, 1-Getting up, 2-Kicking
        self.kick_direction = 0
        self.kick_distance = 0
        self.fat_proxy_cmd = "" if is_fat_proxy else None
        self.fat_proxy_walk = np.zeros(3) # filtered walk parameters for fat proxy
        
        # Tactic-specific variable to prevent double-touch
        self.last_toucher_unum = 0 
        self.init_pos = ([-14,0],[-9,-5],[-9,0],[-9,5],[-5,-5],[-5,0],[-5,5],[-1,-6],[-1,-2.5],[-1,2.25],[-1,6])[self.unum-1] # initial formation


    def beam(self, avoid_center_circle=False):
        r = self.world.robot
        pos = self.init_pos[:] # copy position list 
        self.state = 0

        # Avoid center circle by moving the player back 
        if avoid_center_circle and np.linalg.norm(self.init_pos) < 2.5:
            pos[0] = -2.3 

        if np.linalg.norm(pos - r.loc_head_position[:2]) > 0.1 or self.behavior.is_ready("Get_Up"):
            self.scom.commit_beam(pos, M.vector_angle((-pos[0],-pos[1]))) # beam to initial position, face coordinate (0,0)
        else:
            if self.fat_proxy_cmd is None: # normal behavior
                self.behavior.execute("Zero_Bent_Knees_Auto_Head")
            else: # fat proxy behavior
                self.fat_proxy_cmd += "(proxy dash 0 0 0)"
                self.fat_proxy_walk = np.zeros(3) # reset fat proxy walk


    def move(self, target_2d=(0,0), orientation=None, is_orientation_absolute=True,
             avoid_obstacles=True, priority_unums=[], is_aggressive=False, timeout=3000):
        '''
        Walk to target position
        '''
        r = self.world.robot

        if self.fat_proxy_cmd is not None: # fat proxy behavior
            self.fat_proxy_move(target_2d, orientation, is_orientation_absolute) # ignore obstacles
            return

        if avoid_obstacles:
            target_2d, _, distance_to_final_target = self.path_manager.get_path_to_target(
                target_2d, priority_unums=priority_unums, is_aggressive=is_aggressive, timeout=timeout)
        else:
            distance_to_final_target = np.linalg.norm(target_2d - r.loc_head_position[:2])

        self.behavior.execute("Walk", target_2d, True, orientation, is_orientation_absolute, distance_to_final_target) # Args: target, is_target_abs, ori, is_ori_abs, distance





    def kick(self, kick_direction=None, kick_distance=None, abort=False, enable_pass_command=False):
        '''
        Walk to ball and kick
        NOTE: This function is preserved but not used by the new select_skill logic.
        '''
        
        if self.min_opponent_ball_dist < 1.45 and enable_pass_command:
            self.scom.commit_pass_command()

        self.kick_direction = self.kick_direction if kick_direction is None else kick_direction
        self.kick_distance = self.kick_distance if kick_distance is None else self.kick_distance

        if self.fat_proxy_cmd is None: # normal behavior
            return self.behavior.execute("Basic_Kick", self.kick_direction, abort) # Basic_Kick has no kick distance control
        else: # fat proxy behavior
            return self.fat_proxy_kick()


    def kickTarget(self, strategyData, mypos_2d=(0,0),target_2d=(0,0), abort=False, enable_pass_command=False):
        '''
        Walk to ball and kick
        '''

        # Calculate the vector from the current position to the target position
        vector_to_target = np.array(target_2d) - np.array(mypos_2d)
        
        # Calculate the distance (magnitude of the vector)
        kick_distance = np.linalg.norm(vector_to_target)
        
        # Calculate the direction (angle) in radians
        direction_radians = np.arctan2(vector_to_target[1], vector_to_target[0])
        
        # Convert direction to degrees for easier interpretation (optional)
        kick_direction = np.degrees(direction_radians)


        if strategyData.min_opponent_ball_dist < 1.45 and enable_pass_command:
            self.scom.commit_pass_command()

        self.kick_direction = self.kick_direction if kick_direction is None else kick_direction
        self.kick_distance = self.kick_distance if kick_distance is None else self.kick_distance

        if self.fat_proxy_cmd is None: # normal behavior
            # The player claims Agent.last_toucher_unum
            self.last_toucher_unum = self.unum
            # Basic_Kick is executed (Assumed to be Max Power Kick)
            return self.behavior.execute("Basic_Kick", self.kick_direction, abort) # Basic_Kick has no kick distance control
        else: # fat proxy behavior
            return self.fat_proxy_kick()

    def think_and_send(self):
        
        behavior = self.behavior
        strategyData = Strategy(self.world)
        d = self.world.draw

        if strategyData.play_mode == self.world.M_GAME_OVER:
            pass
        elif strategyData.PM_GROUP == self.world.MG_ACTIVE_BEAM:
            self.beam()
        elif strategyData.PM_GROUP == self.world.MG_PASSIVE_BEAM:
            self.beam(True) # avoid center circle
        elif self.state == 1 or (behavior.is_ready("Get_Up") and self.fat_proxy_cmd is None):
            self.state = 0 if behavior.execute("Get_Up") else 1
        else:
            # Execute the tactical skill logic regardless of play mode (M_BEFORE_KICKOFF etc.)
            # The player will immediately try to chase and kick the ball based on the zone-based strategy.
            self.select_skill(strategyData) 

        #--------------------------------------- 3. Broadcast
        self.radio.broadcast()

        #--------------------------------------- 4. Send to server
        if self.fat_proxy_cmd is None: # normal behavior
            self.scom.commit_and_send( strategyData.robot_model.get_command() )
        else: # fat proxy behavior
            self.scom.commit_and_send( self.fat_proxy_cmd.encode() ) 
            self.fat_proxy_cmd = ""



        

    def select_skill(self,strategyData):
        #--------------------------------------- 2. Decide action
        drawer = self.world.draw
        path_draw_options = self.path_manager.draw_options


        #------------------------------------------------------
        #Role Assignment - Calculate desired positions for drawing and movement fallback
        if strategyData.active_player_unum == strategyData.robot_model.unum: # I am the active player 
            drawer.annotation((0,10.5), "Role Assignment Phase" , drawer.Color.yellow, "status")
        else:
            drawer.clear("status")

        formation_positions = GenerateBasicFormation()
        point_preferences = role_assignment(strategyData.teammate_positions, formation_positions)
        strategyData.my_desired_position = point_preferences[strategyData.player_unum]
        strategyData.my_desried_orientation = strategyData.GetDirectionRelativeToMyPositionAndTarget(strategyData.my_desired_position)

        drawer.line(strategyData.mypos, strategyData.my_desired_position, 2,drawer.Color.blue,"target line")

        # Get current player position and ball position for easy access
        player_pos = self.world.robot.loc_head_position[:2]
        ball_pos = self.world.ball_abs_pos[:2]
        
        opponent_goal = (15, 0)
        
        # Constant for determining if the ball is close enough to attempt a kick
        KICK_RANGE = 2.0 
        ball_distance = np.linalg.norm(ball_pos - player_pos)
        
        my_unum = self.unum
        
        # NOTE: Removed the IsFormationReady check to allow agents to immediately
        # start chasing/kicking, which is necessary for a quick kickoff.

        # ------------------------------------------------------------------
        # ZONE-BASED TACTICAL LOGIC
        # ------------------------------------------------------------------
        
        # Zone Boundaries (for a field spanning -15 to 15 on X)
        X_MID1 = -5.0 # Boundary Zone 1/2
        X_MID2 = 5.0  # Boundary Zone 2/3

        # Determine which zone the ball is in
        ball_x = ball_pos[0]
        ball_zone = 0
        if ball_x < X_MID1:
            ball_zone = 1 # Our Goal Third (X < -5)
        elif ball_x < X_MID2:
            ball_zone = 2 # Middle Third (-5 <= X < 5)
        else:
            ball_zone = 3 # Opponent Goal Third (X >= 5)
            
        
        # --- PLAYER 1 (Goalie/Deep Defender) ---
        if my_unum == 1:
            if ball_zone == 1:
                # Ball in Zone 1: Chase the ball, kick when close
                if ball_distance < KICK_RANGE:
                    drawer.annotation((0,10.5), "P1: Z1 KICK & CLEAR" , drawer.Color.red, "status")
                    print(f"AGENT 1: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: KICK to GOAL ({opponent_goal[0]}, {opponent_goal[1]})")
                    return self.kickTarget(strategyData, strategyData.mypos, opponent_goal)
                else:
                    drawer.annotation((0,10.5), "P1: Z1 CHASE" , drawer.Color.orange, "status")
                    # Always face the opponent goal (orientation 0 degrees) while chasing
                    print(f"AGENT 1: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: MOVE to BALL {ball_pos[0]:.2f}, {ball_pos[1]:.2f}")
                    return self.move(ball_pos, orientation=0, is_orientation_absolute=True)
            else:
                # Ball not in Zone 1: Stay on goal line (-15, y) and face opponent goal
                # We normalize the player's current Y coordinate to stay on the line
                goal_line_pos = (-15.0, player_pos[1]) 
                drawer.annotation((0,10.5), "P1: GOAL LINE DEFENSE" , drawer.Color.blue, "status")
                # Face the opponent goal (orientation 0 degrees)
                print(f"AGENT 1: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: MOVE to GOAL LINE {goal_line_pos[0]:.2f}, {goal_line_pos[1]:.2f}")
                return self.move(goal_line_pos, orientation=0, is_orientation_absolute=True)

        # --- PLAYERS 2 & 3 (Midfielders/Support) ---
        elif my_unum in [2, 3]:
            if ball_zone in [1, 2]:
                # Ball in Zone 1 or 2: Chase ball, kick to Zone 3 player (pass) or clear
                
                # 1. Determine the target for the kick/pass
                closest_target_pos = None
                min_dist = float('inf')
                
                # Check players 4 and 5 (the strikers in Zone 3)
                for unum_index in [3, 4]: 
                    potential_pos = strategyData.teammate_positions[unum_index]
                    # Check if the position exists and is past the X_MID2 line (in Zone 3 or beyond)
                    if potential_pos is not None and potential_pos[0] >= X_MID2:
                        dist = np.linalg.norm(potential_pos - ball_pos)
                        if dist < min_dist:
                            min_dist = dist
                            closest_target_pos = potential_pos
                            
                # Fallback: If no Zone 3 player is found, kick to the opponent goal
                target_pos = opponent_goal
                if closest_target_pos is not None:
                    target_pos = closest_target_pos

                # 2. Execute Move or Kick based on proximity
                if ball_distance < KICK_RANGE:
                    drawer.line(strategyData.mypos, target_pos, 2,drawer.Color.red,"pass line")
                    drawer.annotation((0,10.5), f"P{my_unum}: Z1/2 KICK & PASS" , drawer.Color.red, "status")
                    print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: KICK to PASS TARGET {target_pos[0]:.2f}, {target_pos[1]:.2f}")
                    return self.kickTarget(strategyData, strategyData.mypos, target_pos)
                else:
                    # Move to Ball
                    drawer.annotation((0,10.5), f"P{my_unum}: Z1/2 CHASE & PREP PASS" , drawer.Color.orange, "status")
                    # Calculate orientation to face the pass target while chasing
                    orientation_to_target = M.vector_angle(target_pos - player_pos)
                    print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: MOVE to BALL {ball_pos[0]:.2f}, {ball_pos[1]:.2f}")
                    return self.move(ball_pos, orientation=orientation_to_target, is_orientation_absolute=True)

            else:
                # Ball is in Zone 3: Stay on boundary of Zone 1 and 2 (X=-5) and face opponent goal
                boundary_pos = (-5.0, player_pos[1])
                drawer.annotation((0,10.5), f"P{my_unum}: Z1/2 COVER" , drawer.Color.blue, "status")
                # Face the opponent goal (orientation 0 degrees)
                print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: MOVE to MIDFIELD COVER {boundary_pos[0]:.2f}, {boundary_pos[1]:.2f}")
                return self.move(boundary_pos, orientation=0, is_orientation_absolute=True)

        # --- PLAYERS 4 & 5 (Strikers/Attackers) ---
        elif my_unum in [4, 5]:
            # Strikers chase the ball if it is in Zone 2 or 3 (aggressive midfield press)
            if ball_zone in [2, 3]:
                # 1. Execute Move or Kick based on proximity
                if ball_distance < KICK_RANGE:
                    # Execute Kick: Go to ball and kick to opponent goal
                    drawer.annotation((0,10.5), f"P{my_unum}: Z2/Z3 KICK & SHOOT" , drawer.Color.red, "status")
                    print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: KICK to GOAL ({opponent_goal[0]}, {opponent_goal[1]})")
                    return self.kickTarget(strategyData, strategyData.mypos, opponent_goal)
                else:
                    # Move to Ball: If not close enough, aggressively move to the ball
                    drawer.annotation((0,10.5), f"P{my_unum}: Z2/Z3 CHASE" , drawer.Color.orange, "status")
                    # Move to the ball's position, facing the opponent goal
                    print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: MOVE to BALL {ball_pos[0]:.2f}, {ball_pos[1]:.2f}")
                    return self.move(ball_pos, orientation=0, is_orientation_absolute=True)
            else:
                # Ball is in Zone 1 (Deep Defense): Hold position on the attacking boundary
                boundary_pos = (5.0, player_pos[1])
                drawer.annotation((0,10.5), f"P{my_unum}: Z3 ATTACK HOLD" , drawer.Color.blue, "status")
                # Face the opponent goal (orientation 0 degrees)
                print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: MOVE to ATTACK HOLD {boundary_pos[0]:.2f}, {boundary_pos[1]:.2f}")
                return self.move(boundary_pos, orientation=0, is_orientation_absolute=True)

        # --- Fallback for any other case ---
        else:
            drawer.annotation((0,10.5), f"P{my_unum}: UNKNOWN ROLE - MOVE TO FORMATION" , drawer.Color.blue, "status")
            print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: MOVE to FALLBACK FORMATION {strategyData.my_desired_position[0]:.2f}, {strategyData.my_desired_position[1]:.2f}")
            return self.move(strategyData.my_desired_position, orientation=strategyData.my_desried_orientation)

    

    #--------------------------------------- Fat proxy auxiliary methods


    def fat_proxy_kick(self):
        w = self.world
        r = self.world.robot 
        ball_2d = w.ball_abs_pos[:2]
        my_head_pos_2d = r.loc_head_position[:2]

        if np.linalg.norm(ball_2d - my_head_pos_2d) < 0.25:
            # fat proxy kick arguments: power [0,10]; relative horizontal angle [-180,180]; vertical angle [0,70]
            self.fat_proxy_cmd += f"(proxy kick 10 {M.normalize_deg( self.kick_direction  - r.imu_torso_orientation ):.2f} 20)" 
            self.fat_proxy_walk = np.zeros(3) # reset fat proxy walk
            return True
        else:
            self.fat_proxy_move(ball_2d-(-0.1,0), None, True) # ignore obstacles
            return False


    def fat_proxy_move(self, target_2d, orientation, is_orientation_absolute):
        r = self.world.robot

        target_dist = np.linalg.norm(target_2d - r.loc_head_position[:2])
        target_dir = M.target_rel_angle(r.loc_head_position[:2], r.imu_torso_orientation, target_2d)

        if target_dist > 0.1 and abs(target_dir) < 8:
            self.fat_proxy_cmd += (f"(proxy dash {100} {0} {0})")
            return

        if target_dist < 0.1:
            if is_orientation_absolute:
                orientation = M.normalize_deg( orientation - r.imu_torso_orientation )
            target_dir = np.clip(orientation, -60, 60)
            self.fat_proxy_cmd += (f"(proxy dash {0} {0} {target_dir:.1f})")
        else:
            self.fat_proxy_cmd += (f"(proxy dash {20} {0} {target_dir:.1f})")
