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
        
        # NOTE: Double-touch prevention variable (self.last_toucher_unum) has been removed.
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
        Walk to ball and kick to a specific target.
        The kick power is max/controlled by the Basic_Kick behavior itself.
        '''

        # Calculate the vector from the current position to the target position
        vector_to_target = np.array(target_2d) - np.array(mypos_2d)
        
        # Calculate the distance (magnitude of the vector)
        kick_distance = np.linalg.norm(vector_to_target)
        
        # Calculate the direction (angle)
        direction_radians = np.arctan2(vector_to_target[1], vector_to_target[0])
        
        # Convert direction to degrees
        kick_direction = np.degrees(direction_radians)


        if strategyData.min_opponent_ball_dist < 1.45 and enable_pass_command:
            self.scom.commit_pass_command()

        self.kick_direction = self.kick_direction if kick_direction is None else kick_direction
        self.kick_distance = self.kick_distance if kick_distance is None else self.kick_distance

        if self.fat_proxy_cmd is None: # normal behavior
            # REMOVED: self.last_toucher_unum update for double-touch prevention.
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
        # Role Assignment (Kept for compatibility/drawing, but the custom logic below takes precedence)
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
        KICK_RANGE = 1.45 # Distance check for initiating a kick
        ball_distance = np.linalg.norm(ball_pos - player_pos)
        
        my_unum = self.unum
        
        # ------------------------------------------------------------------
        # HYBRID TACTICAL LOGIC (Opportunistic Kick / Anti-Bunching Chase)
        # ------------------------------------------------------------------
        
        # 1. Opportunistic KICK Check (Applies to ALL players)
        # If ANY player is in range, they take the shot immediately,
        # overriding all other tactical roles.
        if ball_distance < KICK_RANGE:
            drawer.annotation((0,10.5), f"P{my_unum}: IMMEDIATE SHOOTER - KICK/SHOOT" , drawer.Color.red, "status")
            print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: KICK MAX POWER to GOAL {opponent_goal[0]}, {opponent_goal[1]}")
            return self.kickTarget(strategyData, strategyData.mypos, opponent_goal)

        # 2. Positional Role Assignment (Only for players NOT in kick range)

        # Calculate distances and identify the two closest players
        distances_to_ball = [ (idx + 1, dist) 
                              for idx, dist in enumerate(strategyData.teammates_ball_sq_dist[:5]) 
                              if dist is not None ] 

        # Sort by squared distance (ascending) to find the closest unums
        sorted_distances = sorted(distances_to_ball, key=lambda x: x[1])
        
        # Get the unums of the two closest players
        closest_chasers_unums = [unum for unum, dist in sorted_distances[:2]]

        # The two closest players are now the 'Chase' assignment for approaching the ball
        eligible_chasers = closest_chasers_unums
        
        # 3. Decision - Am I one of the two closest? (If not in kick range)
        if my_unum in eligible_chasers:
            # --- CHASER ROLE: Chase the ball ---
            drawer.annotation((0,10.5), f"P{my_unum}: CHASER - CHASE BALL" , drawer.Color.orange, "status")
            print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: MOVE to BALL {ball_pos[0]:.2f}, {ball_pos[1]:.2f}")
            # Move to the ball, always facing the opponent goal (0 degrees)
            return self.move(ball_pos, orientation=0, is_orientation_absolute=True)

        else:
            # --- SUPPORT ROLE: Retreat to Formation and Face Ball ---
            
            # Target position is the player's predefined initial formation position
            retreat_pos = self.init_pos
            
            # Orientation: Face the ball's absolute position
            vector_to_ball = ball_pos - player_pos
            orientation_to_ball = M.vector_angle(vector_to_ball)
            
            # Only the SUPPORT status is needed now
            status_text = "SUPPORT - RETREAT TO FORMATION" 

            drawer.annotation((0,10.5), f"P{my_unum}: {status_text}" , drawer.Color.blue, "status")
            print(f"AGENT {my_unum}: POS=({player_pos[0]:.2f}, {player_pos[1]:.2f}) | ACTION: MOVE to FORMATION {retreat_pos[0]:.2f}, {retreat_pos[1]:.2f} (Facing Ball)")
            
            # Move to formation position, facing the ball
            return self.move(retreat_pos, orientation=orientation_to_ball, is_orientation_absolute=True)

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
