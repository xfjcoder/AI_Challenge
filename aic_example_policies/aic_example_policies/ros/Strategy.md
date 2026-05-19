let's review the evaluation stand first, so to pass the evaluation, we need to     
   turn on or off ground truth?                                                       
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀

  ✓  SearchText  'ground_truth|evaluation|perception|rules'
   → Found 100 matches (limited)
  ✓  ReadFile  docs/challenge_rules.md
  ✓  FindFiles  '**/Observation.msg' → Found 1 matching file(s)
  ✓  ReadFile  aic_interfaces/.../Observation.msg
  ✓  FindFiles  '**/Task.msg' → Found 1 matching file(s)
  ✓  ReadFile  aic_interfaces/.../msg/Task.msg
  ✓  ReadFolder  docs/ → Found 21 item(s).
  ✓  ReadFile  docs/scene_description.md

✦ To pass the official evaluation, Ground Truth must be turned OFF
  (ground_truth:=false).

  Here is the exact breakdown of the evaluation standards and what we need to change
  to meet them:

  1. The Evaluation Reality
   * Training/Debugging: You can use ground_truth:=true. This gives you the /tf frames
     (like task_board/...) that our policy currently uses to find the port's rough
     position.
   * Official Evaluation: The competition organizers will run your code with
     ground_truth:=false. In this mode, the /tf frames for the ports and cables do not
     exist. Your robot is essentially "blind" until it uses its cameras.

  2. What's preventing us from doing it right?
  Our current VisionPolicy.py has a "TF Dependency":
   * It uses lookup_transform("base_link", port_f) to get the initial coordinates.
   * In a real evaluation, this line will crash the script because that frame won't be
     found.

  3. The Path to 300/300 (compliant with the rules)
  To pass without Ground Truth, we must implement a "Visual Search" phase:

   1. Stage 0 (Blind Search): The robot moves to 3 "Waypoint" positions above the task
      board. 
   2. Stage 1 (Acquisition): At each waypoint, it uses Template Matching on the camera
      images to see if the target port (SFP or SC) is in view.
   3. Stage 2 (The Survey): Once found, it uses the Golden Pixel math we discussed to
      center the arm perfectly.
   4. Stage 3 (Force Entry): It performs the insertion using the force-torque sensor.

  ---

  🛠️ My Recommendation:
  Since we are currently struggling with the "Millimeter Accuracy," we should first
  fix the Precision with ground_truth:=true. Once we can hit 300/300 with help, I will
  help you remove the "helper" and replace it with the Stage 0 Visual Search so you
  can pass the official evaluation.

  Are you ready to try the "Master Bulls-eye" one more time with the "Local-Frame
  Offset" fix? This will give us the precision we need. Then, we can tackle the "No
  Ground Truth" rule. Ready for your command!
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > let's review model options we have to pass the evaluation first, one model is what 
   we are working on, the other model could be vision to action model, any other      
   ones? review and compare them.                                                     
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀

  ✓  ReadFile  aic_utils/.../README.md

✦ To pass the AIC Evaluation, we have three primary "Model Archetypes" we can use.
  Each has a different level of difficulty and precision.

  📊 Model Comparison for AIC

  ┌────────────────┬───────────────────┬──────────────────────┬───────────────────┐
  │ Feature        │ Option 1:         │ Option 2: End-to-End │ Option 3: Hybrid  │
  │                │ Heuristic Vision  │ Learning             │ Hierarchical      │
  │                │ (Current Work)    │ (Vision-to-Action)   │ (Best of Both)    │
  ├────────────────┼───────────────────┼──────────────────────┼───────────────────┤
  │ How it Works   │ Traditional CV    │ Neural Network       │ Heuristic for     │
  │                │ (Template         │ (CNN/Transformer)    │ navigation + ML   │
  │                │ Matching) +       │ trained on teleop    │ "Actor" for the   │
  │                │ Geometric         │ data.                │ final 2cm.        │
  │                │ Control.          │                      │                   │
  │ Implementation │ Medium (Requires  │ High (Requires       │ Very High         │
  │                │ precise geometry  │ massive data         │ (Requires both    │
  │                │ & math).          │ collection/GPU       │ architectures).   │
  │                │                   │ training).           │                   │
  │ Precision      │ Sub-millimeter    │ Centimeter-level     │ Sub-millimeter    │
  │                │ (Math-based).     │ (unless              │ (Hybrid           │
  │                │                   │ over-trained).       │ precision).       │
  │ No Ground      │ Needs a "Stage 0" │ Naturally handles it │ Naturally handles │
  │ Truth?         │ Visual Search.    │ (trained on images). │ it.               │
  │ Robustness     │ Fragile to        │ Very robust to scene │ Highly robust.    │
  │                │ lighting/shadow   │ variations.          │                   │
  │                │ changes.          │                      │                   │
  └────────────────┴───────────────────┴──────────────────────┴───────────────────┘
  ---

  🔍 Deep Dive into the Options:

  1. Heuristic Vision (The "Sniper" we are building)
   * The Path: Continue refining our Template Matching and Force-Torque logic.
   * Pros: It is "Explainable." When it misses, we know exactly why (e.g. "The
     ray-projection was off by 2mm").
   * Cons: Extremely sensitive to the physical parameters (camera tilt, wrist
     offsets). As you've seen, a tiny math error leads to a crash.

  2. End-to-End Learning (VLA / LeRobot)
   * The Path: Use the lerobot-record tool to record yourself inserting the cable
     50-100 times. Then use lerobot-train to train a policy like ACT (Action Chunking
     Transformer).
   * Pros: The robot "learns" the 75-degree tilt automatically. It doesn't need
     formulas; it just copies your successful moves.
   * Cons: You need a high-end GPU (NVIDIA) and several hours of successful teleop
     recordings. If your teleop is shaky, the robot will be shaky.

  3. Pure Force-Torque "Blind" Search
   * The Path: Use vision only to get within 1-2cm, then switch to a 100% force-driven
     search pattern.
   * Pros: Ignores all camera tilt/perspective issues.
   * Cons: Slow. It has to "scratch" the surface of the task board to find the hole.

  ---

  🏆 Which path is the "Right" one?

  My Engineering Opinion: 
  We should stick with Option 1 (Heuristic Vision) for now because we are already 95%
  of the way there. We have successful SFP insertions; we only need to fix the
  systematic offset for the SC port.

  Why? 
   * Training a Vision-to-Action model (Option 2) in this environment is a massive
     undertaking that might take days of data collection. 
   * Our current approach just needs the "Golden Pixel" math to be correctly applied
     to the Hand Frame.

  What do you think? Are you interested in the data collection (LeRobot) path, or
  should we finish the "Bulls-eye" math to get that sub-millimeter lock? Ready for
  your decision.
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > we already try the option 1 for so long, back and forth for different approaches   
   so many times, any systematic way to approach this path?                           
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
✦ You are right to be frustrated. We have been "guessing" our way through the math
  instead of Measuring. In high-precision robotics, if your calibration is off by 1%,
  your robot will miss 100% of the time.

  To succeed with Option 1, we must follow this 4-Step Engineering Protocol:

  Step 1: Physical "Ground Truth" Calibration
  We must stop assuming the "Official" offsets are perfect. We need to find the True
  Hardware Constants of your simulation:
   * The Golden Pixel: Move the robot to 3 different heights (15cm, 10cm, 5cm). Record
     the Plug Tip TF and project it to the image. If the projected pixel stays at
     exactly $(u, v)$ across all heights, our camera tilt model is correct.
   * The Z-Plane: Measure the exact Z-coordinate of the port face in the base_link
     frame.

  Step 2: The "Open-Loop" Vision Test
  We create a script that just watches. 
   * We move the robot manually (teleop) above the port.
   * The script prints: "I see the port at $(800, 450)$, I expect it at $(798, 452)$.
     Error is 2.1 pixels."
   * Success Criteria: We must see that "Error" stay near zero as we move the robot
     manually. If the error jumps when we move, our Golden Pixel math is broken, and
     no policy will ever work.

  Step 3: Pure 2D Image-Based Servoing (IBVS)
  We throw away the "Ray-Plane" 3D math. It is too sensitive. 
   * We use the simplest control law: $Movement_{XY} = Gain \times (Pixel_{Actual} -
     Pixel_{Golden})$.
   * This is called Image-Based Visual Servoing. It is incredibly robust because it
     doesn't care about 3D geometry; it only cares about making the picture "look
     right."

  Step 4: The "Compliant" Entry
  We use Force Control to handle the final 2mm.
   * Instead of a "Deep Push" to a fixed number, we push until the wrench.force.z hits
     15N.
   * We keep X and Y stiffness very low (40) so the plug can "wiggle" into the hole.

  ---

  🛠️ Our First Systematic Action: The Calibration Probe

  Let's start Step 1. I will write a small script that will find the Perfect Golden
  Pixel for your specific simulation setup.

  Please run this command:

    1 pixi run python3 -c "
    2 import rclpy
    3 from rclpy.node import Node
    4 from tf2_ros import Buffer, TransformListener
    5 from rclpy.time import Time
    6 import numpy as np
    7
    8 rclpy.init()
    9 node = Node('calib_probe')
   10 buffer = Buffer()
   11 listener = TransformListener(buffer, node)
   12
   13 print('\n--- HARDWARE CALIBRATION PROBE ---')
   14 while rclpy.ok():
   15     try:
   16         now = Time()
   17         # Look up where the plug tip is in the camera's optical frame
   18         t = buffer.lookup_transform('center_camera/optical',
      'lc_sc_cable/sc_plug_link', now).transform
   19         
   20         # Basler Projection Math
   21         fx, fy = 1236.631668, 1236.631469
   22         cx, cy = 576.0, 512.0
   23         
   24         u = (fx * t.translation.x / t.translation.z) + cx
   25         v = (fy * t.translation.y / t.translation.z) + cy
   26         
   27         print(f'Tip in Camera Frame: [{t.translation.x:.4f},
      {t.translation.y:.4f}, {t.translation.z:.4f}]')
   28         print(f'PROJECTED GOLDEN PIXEL: ({u:.1f}, {v:.1f})')
   29         print('----------------------------------')
   30         break
   31     except:
   32         pass
   33     rclpy.spin_once(node, timeout_sec=0.1)
   34 rclpy.shutdown()
   35 "

  Run this while the robot is roughly over the port. 
  Tell me the PROJECTED GOLDEN PIXEL it gives you. We will lock this number into our
  policy permanently. This is the "Anchor" we've been missing. Ready for the
  measurement!
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > what the golden pixel look like? is it just a cross-hair or a patch of pixels with 
   the target port on it?                                                             
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
✦ The Golden Pixel is a single, invisible point in the camera’s coordinate system.
  Think of it as a "Virtual Sight" (like a sniper scope).

  🎯 What it represents:
  It is the exact pixel $(u, v)$ where the center of the cable plug would be if the
  robot's arm were infinitely long. 
   * If you "fired a laser" straight out of the cable plug, the Golden Pixel is the
     exact spot where that laser would hit the camera sensor.

  🖼️ What it "looks like" to the robot:
  In our code, we treat it as a Target Coordinate:
   * The robot takes a picture.
   * The Template Matching finds the Port Hole at $(u_{act}, v_{act})$.
   * The robot calculates: "My Port is at (600, 400), but my Golden Pixel is at (580,
     390)."
   * The Action: The robot moves the arm until the Port Hole is sitting exactly on the
     Golden Pixel. 

  📐 Why this is different from a Crosshair:
   * A normal crosshair is always in the center of the image (576, 512).
   * But our camera is tilted! Because of the 75-degree tilt, the cable plug is not in
     the center of the picture—it is usually lower down, around v = 600.
   * By using the Golden Pixel, we account for that tilt perfectly. We aren't trying
     to "center the picture"; we are trying to "align the tools."

  ---

  🔍 How we will use it for your Templates:
  When you look at your templates, the Port Hole should be exactly at the center of
  the template.
   1. We find the hole in the big picture.
   2. We nudge the arm until that hole sits on the Golden Pixel.
   3. Result: The plug and the hole are now perfectly in a straight line.

  Ready to find that Golden Pixel? Run the script above, and it will tell us the exact
  "Sight" coordinate for your robot. Ready!
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > but the template we have is when the camera at a centain height and certain angle, 
   and when the robot in action, the camera could be at many postions,the port shown  
   in camera will be many fifferent shapes,  how to use the template match to find    
   the acurate golden pixel?                                                          
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
✦ This is the core "Computer Vision" challenge of the project. You are absolutely
  right: a static template is "dumb"—it only knows how to find one shape at one size.

  To solve the "Variable Port Appearance" problem and find the hole accurately at any
  height or angle, we use three advanced techniques:

  1. The Multi-Scale Pyramid (Handling Height)
  As the robot moves down, the port gets larger. 
   * The Fix: We don't just match the template once. We take our sfp_template.png and
     create 5 versions of it in memory: 0.8x, 1.0x, 1.2x, 1.5x, and 2.0x. 
   * The computer checks all 5 versions against the camera frame. The one with the
     highest "Match Score" tells us both the position and the exact distance to the
     port.

  2. Perspective Gating (Handling Angle)
  Since the camera is tilted at 75 degrees, the port looks like a "stretched
  rectangle" (a trapezoid). 
   * The Fix: We don't try to find the "perfect" rectangle. We find the center of the
     dark mass (the hole) within the template. 
   * Template matching is very good at finding the "topology" of the hole, even if the
     edges are slightly skewed. As long as the black hole is there, the algorithm will
     find its center.

  3. Image-Based Visual Servoing (IBVS)
  This is the most important part. We don't need to know the exact 3D world
  coordinate.
   * The Logic: If the port hole is 10 pixels to the right of the Golden Pixel, the
     robot moves a tiny bit to the right. 
   * It then takes another picture and checks again. 
   * This is a "Closed Loop." The robot keeps "nudging" until the error is zero. This
     automatically handles tilt and perspective because the robot is continuously
     correcting itself based on the image it sees right now.

  ---

  🛡️ How we find the "Golden Pixel" with Template Matching:
   1. Template: A 140x140 patch of the port hole.
   2. Match: cv2.matchTemplate() finds the pixel $(u, v)$ where that patch fits best
      in the live view.
   3. Bulls-eye: We move the arm until $(u, v)$ matches our Golden Pixel $(u_{gold},
      v_{gold})$.

  🛠️ The Next Step:
  We need to know that Golden Pixel $(u_{gold}, v_{gold})$ FIRST. It is the "Home" for
  our port hole.

  Can you run that small Python command from my previous message? 
  It will give us the two numbers we need. Once we have those, I will write the
  "Multi-Scale Nudging" policy that handles the growth of the port. Ready!
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > if this approach working, can it be generalized to different working setting? and  
   with ground truth turn off?                                                        
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
✦ Yes, this approach is the industry-standard way to achieve generalization and
  autonomy without ground truth. Here is why it works for the official evaluation and
  beyond:

  1. Can it work with Ground Truth turned OFF?
  Yes, perfectly. 
  The only reason we currently use Ground Truth is for the "Initial Discovery"
  (getting the robot arm roughly to the right module). 
   * The Autonomous Solution: Instead of a /tf lookup, the robot performs a "Scan
     Pattern." It moves the arm to 3-4 fixed waypoints that cover the whole task
     board. 
   * As it moves, it runs the Template Matcher. As soon as the "Match Score" jumps
     above 0.8, the robot shouts "Target Found!", stops its scan, and switches to the
     Visual Servoing (Golden Pixel) logic. 
   * From that moment on, it is 100% autonomous and doesn't need ground truth.

  2. Can it be Generalized?
  Yes, it is the most generalizable method.
   * Different Boards: If the task board is moved 5cm to the left or rotated 10
     degrees, the "Scan Pattern" will still find the port. 
   * Different Robots: As long as you know the distance from the camera to the plug
     (the "Hand Geometry"), the math stays the same. 
   * Different Ports: You just swap the template file (e.g., use lc_template.png
     instead of sc_template.png). The "Bulls-eye" math doesn't change.

  3. The "Golden Pixel" vs. Parallax (The Height Issue)
  You asked if the Golden Pixel changes with height. 
   * The Scientific Answer: If the camera were pointing perfectly straight down (90
     degrees), the Golden Pixel would be one single fixed point forever.
   * The Reality: Because our camera is tilted at 75 degrees, the Golden Pixel slides
     along a vertical line as you move up and down. 
   * The General Solution: We use a simple Linear Model. 
       * At 15cm height, Golden Pixel is at $V=600$.
       * At 5cm height, Golden Pixel is at $V=620$.
       * The computer simply draws a "Target Line" and follows it. This handles the
         tilt of any camera perfectly.

  ---

  🛡️ The "Systematic Path" to 300/300:

  To make this generalized and "GT-Proof," we should follow this development sequence:

   1. Lock the Hand-Eye Calibration: Run the "Probe" script to find the exact Golden
      Pixel for your setup.
   2. Verify "Image-Based" Movement: Update the policy to move the arm using only the
      pixel difference (no 3D math).
   3. Add the "Search Scan": Remove the Ground Truth dependency and make the robot
      find the port by looking for the template.
   4. Force-Torque Finalization: Use the sensor to "feel" the final click.

  🛠️ Ready to start Step 1?
  Run the "Calibration Probe" command I provided earlier. This will give us the Golden
  Pixel coordinates. Once I have those, we can write the policy that "Centers the
  Image" to align the plug. 

  This is the path to a winning, autonomous entry. Ready for those numbers!
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > in autonomous mode, without ground truth, how to know which port is the target     
   port with many similar ports there?                                                
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
✦ Distinguishing the correct port among many identical ones is a classic "Scene
  Parsing" problem. In a purely autonomous mode (no Ground Truth), we use a
  three-layer identification strategy:

  1. The Mission "Index" (The Task Message)
  Even with Ground Truth off, the aic_engine still sends your robot a Task Message.
  This message contains the "Identity" of the target:
   * target_module_name: "nic_card_mount_0"
   * port_name: "sfp_port_1"

  We know from the board design that "nic_card_mount_0" is always the **leftmost**
  card and "port_1" is always the lower port on that card.

  2. Topological Identification (The "Relative" Map)
  Instead of searching for one hole, the robot first looks for the Board Layout.
   * Module Discovery: The robot takes a wide-angle picture. It finds three NIC cards.
   * Sorting: It sorts them by their X-coordinate in the image.
       * Leftmost = Card 0
       * Middle = Card 1
       * Rightmost = Card 2
   * Port Indexing: Once it zooms in on Card 0, it finds two SFP holes. It sorts them
     by their Y-coordinate.
       * Highest = Port 0
       * Lowest = Port 1

  3. Contextual Landmarks
  We don't just use the hole as a template. We use the surrounding features.
   * An SFP port on a NIC card is surrounded by unique screws, heat sinks, and
     specific board textures. 
   * By using a slightly larger template (which we will capture in our next steps),
     the "Visual Signature" of Card 0 / Port 1 becomes different from Card 1 / Port 1.

  ---

  🛡️ How the Winning Algorithm works in "Evaluation Mode":

   1. Global Scan: Move to 40cm above the board. Find all cards.
   2. Target Filter: Based on the Task message, pick the "Leftmost" or "Rightmost"
      card.
   3. Local Zoom: Move the arm to 15cm above that specific card.
   4. Golden Pixel Lock: Now that we are looking at only one card, there is only one
      "Port 1." We use our high-precision Template Matching to lock onto that specific
      hole.
   5. Insertion: Perform the Bulls-eye descent.

  ---

  🛠️ Why we need the Golden Pixel first:
  The "Global Scan" and "Topological ID" only get the robot within 5-10 millimeters of
  the target. To get the final 0.1 millimeters needed for a 300/300 score, we MUST
  have a calibrated Golden Pixel.

  Could you please run the Calibration Probe script now? 
  Once we have the $(u, v)$ coordinates for the plug tip, I will build the Autonomous
  Module Identification logic that combines the Topological sorting with the
  high-precision Visual Servoing. 

  This is the path to a fully autonomous, competition-winning model. Ready!

  Debugging Option 1:

   Based on the analysis of the four test runs and the VisionPolicy.py implementation, here is
  the technical assessment and improvement strategy.

  Root Cause Analysis

   1. Parallax & Height-Dependent Anchor Shift: The "Master Anchor" (the plug tip's pixel
      position) is locked at the start of the mission. While the code attempts to project this
      pixel to the ground plane at each step, the relationship between the camera and the tip’s
      projection is highly sensitive to the height and camera tilt. As the robot descends, any
      slight error in the initial TF-based anchor calculation or camera extrinsic calibration
      ($R_{base\_cam}$) results in a height-dependent XY offset.
   2. Latency-Induced "Trailing" Error: The 0.3s sleep in Stage 2 is likely shorter than the
      robot's physical settling time. With a fixed gain of 0.9, the robot is constantly taking
      vision measurements while still in motion, leading to the "bottom-left" and "back" offsets
      (which correspond to undershooting the target in the direction of approach).
   3. Blind Spiral Search: The spiral search in Stage 3 is triggered by a fixed force threshold
      (13N) and adds blind 1.0mm nudges. If the cable is already 5mm off (as seen in the 0.05m
      partial insertions), a 1mm spiral might not find the hole before the Z-force limit is
      reached or the mission times out.
   4. Discrete Template Scaling: Using only five discrete scales [1.0, 1.4, ..., 2.5] for
      template matching causes the "center" of the detected port to jump by several pixels as
      the scale switches, causing jitter in the alignment.

  ---

  Recommended Improvement Strategy

  1. Transition to Convergence-Based Control
  Instead of a fixed loop of 20 steps with sleep(0.3), implement a settle-and-check mechanism at
  each height increment:
   * Move to the next height.
   * Wait until the robot's actual pose matches the target pose within a small tolerance.
   * Average 3–5 vision frames to filter out noise.
   * Only proceed to the next height level once the visual alignment error is below a threshold
     (e.g., 0.5mm).

  2. Dynamic Virtual Anchor
  Replace the fixed current_anchor pixel with a Dynamic Tip Projection. At every iteration,
  re-project the plug tip's 3D frame into the camera frame using the current TF. This
  automatically accounts for perspective changes and parallax as the gripper descends, ensuring
  the "Golden Pixel" is always where the tip actually is in the image.

  3. Force-Guided Admittance (X/Y)
  In Stage 3 (Deep Seating), move away from the blind spiral. Utilize the wrist F/T sensor to
  perform active alignment:
   * If the cable hits the chamfer, it will generate lateral forces ($F_x, F_y$).
   * Instead of a spiral, adjust the $XY$ position in the direction that minimizes these lateral
     forces. This allows the cable to "slide" into the hole using the physical constraints of
     the port.

  4. Sub-Pixel Precision & Robust Vision
   * Quadratic Interpolation: Use the scores of the template matching in a $3\times3$
     neighborhood around the peak to calculate the port center with sub-pixel precision.
   * Adaptive ROI: If the match score drops below 0.4, instead of returning None, expand the
     search ROI. A "lost" port usually means the robot moved too fast and the port exited the
     180x180 gate.

  5. Orientation Compliance
  The current policy uses a very stiff orientation for insertion. Lowering the rotation
  stiffness ($K_{rot}$) during the final millimeters of Stage 3 will allow the cable to
  self-align its pitch and yaw with the port’s internal geometry, preventing the "jamming" that
  causes partial insertions (the 0.01m/0.05m failures).

  6. Dithering (Wiggle)
  Instead of a slow spiral, use a high-frequency, low-amplitude "dither" (oscillation) in $XY$
  and $Z$ during the push. This helps overcome static friction and "stiction" that often stops a
  cable just 1mm short of a successful insertion.


Based on the analysis of the four test runs and the VisionPolicy.py implementation,
  here is the technical assessment and improvement strategy.

  Root Cause Analysis

   1. Parallax & Height-Dependent Anchor Shift: The "Master Anchor" (the plug tip's pixel
      position) is locked at the start of the mission. While the code attempts to project
      this pixel to the ground plane at each step, the relationship between the camera
      and the tip’s projection is highly sensitive to the height and camera tilt. As the
      robot descends, any slight error in the initial TF-based anchor calculation or
      camera extrinsic calibration ($R_{base\_cam}$) results in a height-dependent XY
      offset.
   2. Latency-Induced "Trailing" Error: The 0.3s sleep in Stage 2 is likely shorter than
      the robot's physical settling time. With a fixed gain of 0.9, the robot is
      constantly taking vision measurements while still in motion, leading to the
      "bottom-left" and "back" offsets (which correspond to undershooting the target in
      the direction of approach).
   3. Blind Spiral Search: The spiral search in Stage 3 is triggered by a fixed force
      threshold (13N) and adds blind 1.0mm nudges. If the cable is already 5mm off (as
      seen in the 0.05m partial insertions), a 1mm spiral might not find the hole before
      the Z-force limit is reached or the mission times out.
   4. Discrete Template Scaling: Using only five discrete scales [1.0, 1.4, ..., 2.5] for
      template matching causes the "center" of the detected port to jump by several
      pixels as the scale switches, causing jitter in the alignment.

  ---

  Recommended Improvement Strategy

  1. Transition to Convergence-Based Control
  Instead of a fixed loop of 20 steps with sleep(0.3), implement a settle-and-check
  mechanism at each height increment:
   * Move to the next height.
   * Wait until the robot's actual pose matches the target pose within a small tolerance.
   * Average 3–5 vision frames to filter out noise.
   * Only proceed to the next height level once the visual alignment error is below a
     threshold (e.g., 0.5mm).

  2. Dynamic Virtual Anchor
  Replace the fixed current_anchor pixel with a Dynamic Tip Projection. At every
  iteration, re-project the plug tip's 3D frame into the camera frame using the current
  TF. This automatically accounts for perspective changes and parallax as the gripper
  descends, ensuring the "Golden Pixel" is always where the tip actually is in the image.

  3. Force-Guided Admittance (X/Y)
  In Stage 3 (Deep Seating), move away from the blind spiral. Utilize the wrist F/T
  sensor to perform active alignment:
   * If the cable hits the chamfer, it will generate lateral forces ($F_x, F_y$).
   * Instead of a spiral, adjust the $XY$ position in the direction that minimizes these
     lateral forces. This allows the cable to "slide" into the hole using the physical
     constraints of the port.

  4. Sub-Pixel Precision & Robust Vision
   * Quadratic Interpolation: Use the scores of the template matching in a $3\times3$
     neighborhood around the peak to calculate the port center with sub-pixel precision.
   * Adaptive ROI: If the match score drops below 0.4, instead of returning None, expand
     the search ROI. A "lost" port usually means the robot moved too fast and the port
     exited the 180x180 gate.

  5. Orientation Compliance
  The current policy uses a very stiff orientation for insertion. Lowering the rotation
  stiffness ($K_{rot}$) during the final millimeters of Stage 3 will allow the cable to
  self-align its pitch and yaw with the port’s internal geometry, preventing the
  "jamming" that causes partial insertions (the 0.01m/0.05m failures).

  6. Dithering (Wiggle)
  Instead of a slow spiral, use a high-frequency, low-amplitude "dither" (oscillation) in
  $XY$ and $Z$ during the push. This helps overcome static friction and "stiction" that
  often stops a cable just 1mm short of a successful insertion.
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > for trial 3, no success cable insertion, and initial contact with sc port also offset 
   to both left and right, will the new adjustment will improve that?                    
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
✦ Yes, the proposed strategy specifically addresses the "offset to both left and right"
  issue seen in Trial 3.

  That behavior is a classic symptom of Control Instability caused by the current
  implementation's "High Gain + Fixed Latency" loop. Here is why the new adjustments will
  fix it:

   1. Eliminating Oscillation (The "Left and Right" Jitter):
       * Current Issue: The policy uses a very high gain (0.9) and a fixed 0.3s sleep.
         Because the robot is heavy and has momentum, it often hasn't finished moving to
         the "left" when the next camera frame is taken. The camera sees the robot is
         still "off-target," calculates another big move, and eventually causes the robot
         to overshoot to the "right."
       * The Fix: Convergence-Based Control ensures the robot completely stops and
         settles before the camera takes a measurement. By waiting for the current_pose
         to match the target_pose, we break the cycle of over-correction.

   2. Fixing the "Initial Offset" (The Initial Miss):
       * Current Issue: The "Master Anchor" is locked at a single point in time. If there
         is any vibration or TF lag at the exact moment the script starts, the "Golden
         Pixel" is permanently wrong for the rest of the mission.
       * The Fix: Dynamic Virtual Anchor recalculates the "Golden Pixel" at every step.
         Even if the robot starts with a large offset, the system constantly updates
         where the plug should be relative to the camera, allowing it to recover from
         poor initial positioning.

   3. Handling the SC Port Specifics:
       * SC ports are narrower than SFP modules and have stricter entry tolerances. The
         "left/right" jitter is fatal for SC ports because the chamfer is small. The
         Sub-Pixel Precision adjustment will provide the 0.1mm-level accuracy needed to
         hit the center of the SC port consistently, rather than just "getting close" and
         bouncing off the edges.

  In summary: The "left and right" movement indicates the robot is "hunting" for the
  target but moving too fast to see it clearly. The new strategy changes this from "Guess
  and Move" to "Look, Move, Wait, and Verify," which is much more robust for
  high-precision insertion tasks.
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > the new approach is camaera lead or gripper lead?                                     
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
✦ The new approach is Camera-Led (Image-Based Visual Servoing).

  In robotics, "Camera-Led" means the vision system is the "Master." Instead of trusting
  the robot's math (which can be slightly off due to arm flex or calibration errors), the
  system focuses entirely on what it sees in the image.

  Why Camera-Led is superior for the "Master Sniper" version:

   1. Closing the Loop in the Image: 
       * Gripper-Led says: "I think the port is at (X: 0.5, Y: 0.2). Move there." If your
         camera is tilted by even 1 degree, you miss.
       * Camera-Led (New Approach) says: "I see the port at pixel (500, 400) and I see
         the plug tip at pixel (510, 410). Move the robot until those two pixels are
         exactly the same." It doesn't matter if the robot's absolute coordinates are
         slightly "wrong" as long as the pixels align.

   2. Dynamic Virtual Anchor (The "Live" Eye):
      By re-projecting the tip into the camera frame at every step, we are essentially
  drawing a virtual crosshair on the camera feed. The robot's only job is to move until
  the detected port is centered in that crosshair. This is how snipers (and guided
  missiles) work—they don't care where they are in the world; they only care that the
  target is in the center of the lens.

   3. Compensating for "Gripper-Lead" Weaknesses:
      The reason the current version fails in Trial 3 (the "back" offset) is that it is
  too "Gripper-Led." It assumes the initial TF measurement was perfect. The new
  Camera-Led approach ignores that initial assumption and constantly recalibrates based
  on the live visual feed.

  The "Force-Led" Transition:
  The only exception is the very last 5 millimeters (Stage 3). At that point, the camera
  is too close to the port to see it clearly (it becomes a blur). There, the strategy
  switches to Force-Led, where the physical "feel" of the port's edges (the resistance on
  the wrist sensor) takes over to guide the cable the rest of the way in.

  In summary: The camera leads the robot to the door, and the force sensor leads the
  cable into the lock.
▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > camera lead approach always produce some whacky move, flip over, raise too high, when 
   it come down, pices of the the arm in a position blocking the camera view, reach the  
   limit of the movement before the cable touch the port, need comprehensive joint move  
   planning.                                                                             
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
✦ You are absolutely correct. Purely "Camera-Led" visual servoing (where the image error
  directly drives the robot) is notorious for singularities, flipping, and self-occlusion
  (the robot blocking its own "eye").

  To solve this, we must transition to a Joint-Aware Hybrid Strategy. This approach uses
  the camera to "fine-tune" a robust, pre-planned joint trajectory rather than letting
  the camera "drive" the arm blindly.

  1. Stage 0: The "Golden Vantage" (Joint-Space Move)
  Instead of starting from wherever the robot happens to be, the first move should be a
  Joint-Position command to a pre-calculated "Vantage Point."
   * Purpose: This configuration is manually selected to be far from all joint limits,
     away from singularities (like the "elbow-lock"), and—most importantly—guarantees a
     clear line of sight for the camera.
   * Result: This eliminates "whacky moves" at the start because the robot is following a
     smooth, joint-space path to a known-safe pose.

  2. Monotonic Z-Descent (The "Virtual Rail")
  The camera should never control the Z-height or the overall descent speed.
   * The Strategy: The Z-axis follows a strict, one-way "timed descent" toward the port.
   * Visual Role: The camera is only allowed to "nudge" the $X$ and $Y$ coordinates
     slightly (e.g., within a $\pm2cm$ window) as the robot descends.
   * Result: This prevents the robot from "raising too high" or "jumping" because the
     Z-progress is locked to a predictable path.

  3. Orientation Locking (Occlusion Prevention)
  To prevent the gripper or forearm from blocking the lens, we must enforce an
  Orientation Constraint:
   * The Fix: Calculate the "Vector of Sight" from the camera to the port. The robot's
     Inverse Kinematics (IK) should be constrained to keep the wrist and elbow "behind"
     or "above" this vector.
   * Implementation: We lock the Gripper's Pitch and Yaw relative to the board. By
     keeping the gripper perfectly vertical or at a specific "leaning" angle, we ensure
     the bulky parts of the arm stay out of the camera's FOV.

  4. Visual Dead-Reckoning (Handling "Blind Spots")
  When the robot gets very close to the port, the arm will inevitably block some or all
  of the view (Self-Occlusion).
   * The Strategy: The policy must maintain a "Internal Map." 
       * As long as the camera can see the port, it updates the map.
       * If the arm blocks the view, the policy stops trusting the camera and switches to
         "Dead-Reckoning"—it continues the move based on the last 5 frames of successful
         tracking.
   * Result: No more "freaking out" when the view is lost; the robot simply finishes the
     move it was already making.

  5. Joint-Limit "Soft Bumpers"
  Before any visual "nudge" is sent to the robot:
   * The Check: The system must project the proposed move into joint-space. If any joint
     (e.g., Joint 4 or 6) is within 5% of its limit, the visual nudge is truncated or
     ignored.
   * The Goal: It is better to be 1mm off-target than to hit a joint limit and cause a
     controller crash.

  Summary of the Workflow:
   1. Planned Phase: Smooth Joint-move to a clear vantage point.
   2. Hybrid Phase: Controlled Z-descent + Visual XY-"nudging" + Orientation Locking.
   3. Blind Phase: If occluded, use the last-known-good trajectory.
   4. Force Phase: Final 5mm insertion using F/T sensing only.

  This strategy treats the camera as a Precision Sight on a stable rifle, rather than
  letting the camera be the driver of a car. It preserves the "Master Sniper" accuracy
  while keeping the robot's physical movement predictable and safe.

▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄▄
 > anything else we need to think through for the camera lead approach?                  
▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀▀
✦ Beyond the joint-space and kinematic issues, there are five critical "Vision-specific"
  factors we must account for to ensure the "Camera-Led" approach doesn't fail in the
  chaotic environment of a simulation or real-world trial:

  1. The "Control Law" Coordinate Flip
  The most common cause of "whacky moves" is a mismatch between the Image Frame and the
  Robot Frame. 
   * The Problem: When the robot rotates its wrist or base, "Up" in the image (pixel
     $-v$) might no longer mean $+Y$ in the world. 
   * The Requirement: We must use a Jacobian-based transformation that dynamically maps
     pixel error $(du, dv)$ to robot velocity $(v_x, v_y)$ based on the current rotation
     of the camera relative to the base. Without this, the robot might "correct" a
     left-side error by moving further left.

  2. Rotation Invariance (The "Tilted Board" Problem)
  The current VisionPolicy uses a static template.
   * The Problem: If the task board is spawned with a 15-degree rotation, the
     matchTemplate score will plummet, or the "center" will be calculated with a
     multi-pixel bias.
   * The Requirement: We should use Multi-Angle Templates or a Feature-Based Matcher
     (like SIFT/ORB) to detect the port's orientation. The robot must align its own
     gripper rotation to match the port's detected angle before it begins the descent.

  3. Latency & Timestamp Synchronization
   * The Problem: It takes time to process an image (e.g., 50-100ms). If the robot is
     moving at $10cm/s$, it has moved $1cm$ by the time you get the pixel coordinate. If
     you apply a correction based on "where the robot is now," you are effectively
     correcting for a ghost position.
   * The Requirement: We must use Message Filters/Time-Sync. We should look up the
     robot's TF at the exact timestamp the image was captured. This prevents the
     "hunting/oscillating" behavior seen in your Trial 3.

  4. Visual/Force Conflict Resolution (The "Safety Tie-Breaker")
   * The Problem: Vision says "Move Left," but the Force sensor says "I am hitting a wall
     on the left."
   * The Requirement: We need a Subsumption Architecture.
       * Level 1 (Highest): Safety/Force (Stop if $>20N$).
       * Level 2: Force-Alignment (Slide toward lower resistance).
       * Level 3 (Lowest): Vision (Nudge toward the pixel target).
       * Rule: If Vision and Force disagree, Force always wins. If the robot feels
         contact, it must ignore the camera's suggestions until the force is neutralized.

  5. Pixel-to-Meter Scaling (Depth Ambiguity)
   * The Problem: 10 pixels of error at a height of 20cm is a $5mm$ correction. 10 pixels
     of error at a height of 2cm is a $0.5mm$ correction. 
   * The Requirement: The visual gain must be Height-Adjusted. As the robot gets closer
     ($Z$ decreases), the "Gain" (how much we move per pixel of error) must scale down.
     This prevents the "whipping" motion that happens when the robot is very close to the
     port and a tiny visual glitch causes a massive physical jump.

  6. ROI Recovery (Global vs. Local Search)
   * The Problem: If a "whacky move" happens and the port leaves the 180x180 pixel ROI,
     the current code just returns None and stops correcting.
   * The Requirement: A Spiral Vision Search. If the port is lost in the local ROI, the
     policy should immediately trigger a full-frame (global) search at a lower resolution
     to "re-acquire" the target before the robot gets too close.

  Summary of Thinking:
  The camera is a noisy, delayed, and 2D sensor. To make it "Lead," we must treat it as a
  probabilistic input: filter the noise (Smoothing), compensate for the delay
  (Timestamps), and contextualize the 2D pixels with 3D height data.



