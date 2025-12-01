import React, { useState, useEffect, useRef, useCallback } from 'react';
import { createRoot } from 'react-dom/client';
import { GoogleGenAI } from "@google/genai";

// --- Types & Constants ---
const GRID_SIZE = 40;
const CELL_SIZE = 15;
const COLS = 40;
const ROWS = 25;

type Point = { x: number; y: number };
type NodeType = 'empty' | 'obstacle' | 'start' | 'end';

interface Node {
  x: number;
  y: number;
  type: NodeType;
  g: number;
  h: number;
  f: number;
  parent: Node | null;
  costMultiplier: number; // For ESDF simulation
}

// --- Algorithm Helpers ---

// Euclidean distance
const distance = (a: Point, b: Point) => Math.sqrt(Math.pow(a.x - b.x, 2) + Math.pow(a.y - b.y, 2));

// Simple Priority Queue implementation
class PriorityQueue<T> {
  items: { element: T; priority: number }[] = [];
  enqueue(element: T, priority: number) {
    const qElement = { element, priority };
    let added = false;
    for (let i = 0; i < this.items.length; i++) {
      if (this.items[i].priority > qElement.priority) {
        this.items.splice(i, 0, qElement);
        added = true;
        break;
      }
    }
    if (!added) this.items.push(qElement);
  }
  dequeue() {
    return this.items.shift();
  }
  isEmpty() {
    return this.items.length === 0;
  }
}

// --- Component ---

const App = () => {
  const [mode, setMode] = useState<'edit' | 'simulate'>('simulate');
  const [algorithm, setAlgorithm] = useState<'baseline' | 'proposed'>('baseline');
  const [grid, setGrid] = useState<Node[][]>([]);
  const [start, setStart] = useState<Point>({ x: 5, y: 12 });
  const [end, setEnd] = useState<Point>({ x: 34, y: 12 });
  const [path, setPath] = useState<Point[]>([]);
  const [esdfMap, setEsdfMap] = useState<number[][]>([]);
  const canvasRef = useRef<HTMLCanvasElement>(null);

  // Initialize Grid
  useEffect(() => {
    resetGrid();
  }, []);

  const resetGrid = () => {
    const newGrid: Node[][] = [];
    for (let y = 0; y < ROWS; y++) {
      const row: Node[] = [];
      for (let x = 0; x < COLS; x++) {
        row.push({
          x, y,
          type: 'empty',
          g: 0, h: 0, f: 0,
          parent: null,
          costMultiplier: 1
        });
      }
      newGrid.push(row);
    }
    // Add some default obstacles
    addDefaultObstacles(newGrid);
    setGrid(newGrid);
  };

  const addDefaultObstacles = (g: Node[][]) => {
    // A U-shape or clutter to demonstrate corner cutting vs safety
    for (let i = 10; i < 20; i++) {
      g[8][i].type = 'obstacle';
      g[16][i].type = 'obstacle';
    }
    g[12][20].type = 'obstacle';
    g[13][20].type = 'obstacle';
    g[11][20].type = 'obstacle';
  };

  // Compute ESDF (Simplified as Distance Transform)
  const computeESDF = (currentGrid: Node[][]) => {
    const distMap = Array(ROWS).fill(0).map(() => Array(COLS).fill(Infinity));
    const obstaclePoints: Point[] = [];

    // Find obstacles
    for (let y = 0; y < ROWS; y++) {
      for (let x = 0; x < COLS; x++) {
        if (currentGrid[y][x].type === 'obstacle') {
          obstaclePoints.push({ x, y });
          distMap[y][x] = 0;
        }
      }
    }

    // Brute force distance transform (fast enough for small grid)
    let maxDist = 0;
    for (let y = 0; y < ROWS; y++) {
      for (let x = 0; x < COLS; x++) {
        if (currentGrid[y][x].type === 'obstacle') continue;
        let minDist = Infinity;
        for (const obs of obstaclePoints) {
          const d = Math.sqrt(Math.pow(x - obs.x, 2) + Math.pow(y - obs.y, 2));
          if (d < minDist) minDist = d;
        }
        // If no obstacles, dist is large
        if (minDist === Infinity) minDist = 10; 
        distMap[y][x] = minDist;
        if (minDist > maxDist) maxDist = minDist;
      }
    }
    return distMap;
  };

  // Run Path Planning
  const runPlanning = useCallback(() => {
    if (grid.length === 0) return;

    // 1. Compute Cost Field
    // If 'proposed', we use ESDF to penalize closeness. 
    // If 'baseline', cost is uniform (1) unless obstacle.
    const distMap = computeESDF(grid);
    setEsdfMap(distMap);

    const openSet = new PriorityQueue<Node>();
    const closedSet = new Set<string>();

    // Reset grid calculations
    const workingGrid = grid.map(row => row.map(node => ({ ...node, g: Infinity, f: Infinity, parent: null })));
    
    const startNode = workingGrid[start.y][start.x];
    const endNode = workingGrid[end.y][end.x];

    startNode.g = 0;
    startNode.f = distance(start, end);
    openSet.enqueue(startNode, startNode.f);

    while (!openSet.isEmpty()) {
      const current = openSet.dequeue()!.element;

      if (current.x === end.x && current.y === end.y) {
        // Reconstruct path
        const newPath: Point[] = [];
        let curr: Node | null = current;
        while (curr) {
          newPath.push({ x: curr.x, y: curr.y });
          curr = curr.parent;
        }
        setPath(newPath.reverse());
        return;
      }

      const key = `${current.x},${current.y}`;
      if (closedSet.has(key)) continue;
      closedSet.add(key);

      const neighbors = [
        { x: 0, y: -1 }, { x: 0, y: 1 }, { x: -1, y: 0 }, { x: 1, y: 0 },
        { x: -1, y: -1 }, { x: 1, y: -1 }, { x: -1, y: 1 }, { x: 1, y: 1 } // Diagonals
      ];

      for (const n of neighbors) {
        const nx = current.x + n.x;
        const ny = current.y + n.y;

        if (nx >= 0 && nx < COLS && ny >= 0 && ny < ROWS) {
          const neighbor = workingGrid[ny][nx];
          if (neighbor.type === 'obstacle' || closedSet.has(`${nx},${ny}`)) continue;

          // CORE DIFFERENCE: Cost Calculation
          let movementCost = Math.sqrt(n.x * n.x + n.y * n.y); // 1 or 1.414

          if (algorithm === 'proposed') {
            // Safety Cost Function: High cost if close to obstacle (small distance)
            // J_obs ~ 1 / distance
            const dist = distMap[ny][nx];
            const safetyThreshold = 4.0; 
            if (dist < safetyThreshold) {
              // Exponential penalty for getting too close
               movementCost +=  15 * Math.pow((safetyThreshold - dist) / safetyThreshold, 2);
            }
          }

          const tentativeG = current.g + movementCost;

          if (tentativeG < neighbor.g) {
            neighbor.parent = current;
            neighbor.g = tentativeG;
            neighbor.h = distance({ x: nx, y: ny }, end);
            neighbor.f = neighbor.g + neighbor.h;
            openSet.enqueue(neighbor, neighbor.f);
          }
        }
      }
    }
    setPath([]); // No path found
  }, [grid, start, end, algorithm]);

  useEffect(() => {
    runPlanning();
  }, [runPlanning]);

  // Drawing
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas || grid.length === 0) return;
    const ctx = canvas.getContext('2d');
    if (!ctx) return;

    ctx.clearRect(0, 0, canvas.width, canvas.height);

    // Draw Grid / ESDF
    for (let y = 0; y < ROWS; y++) {
      for (let x = 0; x < COLS; x++) {
        const cell = grid[y][x];
        const px = x * CELL_SIZE;
        const py = y * CELL_SIZE;

        if (cell.type === 'obstacle') {
          ctx.fillStyle = '#333';
          ctx.fillRect(px, py, CELL_SIZE, CELL_SIZE);
        } else if (algorithm === 'proposed' && esdfMap.length > 0) {
          // Visualize ESDF heat
          const dist = esdfMap[y][x];
          const maxSafe = 5;
          const intensity = Math.max(0, 1 - dist / maxSafe);
          // Red tint near obstacles
          ctx.fillStyle = `rgba(255, ${255 - intensity * 200}, ${255 - intensity * 200}, 0.3)`;
          ctx.fillRect(px, py, CELL_SIZE, CELL_SIZE);
        }
        
        ctx.strokeStyle = '#eee';
        ctx.strokeRect(px, py, CELL_SIZE, CELL_SIZE);
      }
    }

    // Draw Start/End
    ctx.fillStyle = 'green';
    ctx.beginPath();
    ctx.arc(start.x * CELL_SIZE + CELL_SIZE/2, start.y * CELL_SIZE + CELL_SIZE/2, CELL_SIZE/2, 0, Math.PI * 2);
    ctx.fill();

    ctx.fillStyle = 'red';
    ctx.beginPath();
    ctx.arc(end.x * CELL_SIZE + CELL_SIZE/2, end.y * CELL_SIZE + CELL_SIZE/2, CELL_SIZE/2, 0, Math.PI * 2);
    ctx.fill();

    // Draw Path
    if (path.length > 0) {
      ctx.beginPath();
      ctx.moveTo(path[0].x * CELL_SIZE + CELL_SIZE/2, path[0].y * CELL_SIZE + CELL_SIZE/2);
      for (const p of path) {
        ctx.lineTo(p.x * CELL_SIZE + CELL_SIZE/2, p.y * CELL_SIZE + CELL_SIZE/2);
      }
      ctx.strokeStyle = algorithm === 'proposed' ? '#2196F3' : '#FF9800';
      ctx.lineWidth = 3;
      ctx.stroke();
    }

  }, [grid, path, algorithm, esdfMap, start, end]);

  // Interaction
  const handleCanvasClick = (e: React.MouseEvent) => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const rect = canvas.getBoundingClientRect();
    const x = Math.floor((e.clientX - rect.left) / CELL_SIZE);
    const y = Math.floor((e.clientY - rect.top) / CELL_SIZE);

    if (x >= 0 && x < COLS && y >= 0 && y < ROWS) {
      const newGrid = [...grid];
      // Toggle obstacle
      if (newGrid[y][x].type === 'empty') newGrid[y][x].type = 'obstacle';
      else if (newGrid[y][x].type === 'obstacle') newGrid[y][x].type = 'empty';
      setGrid(newGrid);
    }
  };

  return (
    <div style={{ fontFamily: 'Inter, sans-serif', maxWidth: '1000px', margin: '0 auto', padding: '20px', color: '#1a1a1a' }}>
      <header style={{ marginBottom: '30px', borderBottom: '1px solid #eee', paddingBottom: '20px' }}>
        <h1 style={{ fontSize: '24px', fontWeight: '700', marginBottom: '8px' }}>
          第 4 章 基于 ESDF 梯度场的局部路径规划算法优化
        </h1>
        <p style={{ color: '#666', fontSize: '16px' }}>
          替代原方案中的 "DL-IAPS" 与 "安全行驶走廊"，采用 <strong>ESDF 势场</strong> 实现更平滑、鲁棒的局部规划。
        </p>
      </header>

      <div style={{ display: 'grid', gridTemplateColumns: '1fr 350px', gap: '40px' }}>
        
        {/* Left: Simulation */}
        <div>
          <div style={{ background: '#f8f9fa', padding: '20px', borderRadius: '12px', marginBottom: '20px' }}>
            <div style={{ display: 'flex', justifyContent: 'space-between', alignItems: 'center', marginBottom: '15px' }}>
              <h2 style={{ fontSize: '18px', margin: 0 }}>算法仿真对比 (Interactive Simulation)</h2>
              <div style={{ display: 'flex', gap: '10px' }}>
                <button 
                  onClick={() => setAlgorithm('baseline')}
                  style={{
                    padding: '8px 16px', borderRadius: '6px', border: 'none', cursor: 'pointer',
                    background: algorithm === 'baseline' ? '#FF9800' : '#e0e0e0',
                    color: algorithm === 'baseline' ? 'white' : 'black',
                    fontWeight: 500
                  }}
                >
                  原方案 (Baseline)
                </button>
                <button 
                  onClick={() => setAlgorithm('proposed')}
                  style={{
                    padding: '8px 16px', borderRadius: '6px', border: 'none', cursor: 'pointer',
                    background: algorithm === 'proposed' ? '#2196F3' : '#e0e0e0',
                    color: algorithm === 'proposed' ? 'white' : 'black',
                    fontWeight: 500
                  }}
                >
                  新方案 (ESDF)
                </button>
              </div>
            </div>
            
            <canvas 
              ref={canvasRef}
              width={COLS * CELL_SIZE}
              height={ROWS * CELL_SIZE}
              onClick={handleCanvasClick}
              style={{ background: 'white', borderRadius: '4px', cursor: 'pointer', border: '1px solid #ddd', width: '100%' }}
            />
            
            <p style={{ fontSize: '14px', color: '#666', marginTop: '10px' }}>
              <strong style={{color: algorithm === 'baseline' ? '#FF9800' : '#2196F3'}}>
                {algorithm === 'baseline' ? '原方案效果:' : '新方案效果:'}
              </strong>{' '}
              {algorithm === 'baseline' 
                ? '路径倾向于紧贴障碍物边缘以缩短距离（类似于几何最短路径）。虽然无碰撞，但在传感器存在误差时极易发生刮蹭，且不符合人类“保持安全距离”的驾驶习惯。'
                : '基于 ESDF 势场，路径自动与障碍物（黑色）保持安全缓冲（红色泛光区域）。这不仅提高了安全性，也通过连续的梯度优化替代了原有的硬约束，使求解更稳定。'
              }
            </p>
            <p style={{ fontSize: '12px', color: '#999' }}>点击网格空白处可添加/移除障碍物。</p>
          </div>
        </div>

        {/* Right: Technical Documentation */}
        <div style={{ height: '600px', overflowY: 'auto', paddingRight: '10px' }}>
          <h3 style={{ fontSize: '18px', borderBottom: '2px solid #2196F3', paddingBottom: '8px', display: 'inline-block' }}>
            第 4 章 优化方案设计详解
          </h3>
          
          <div style={{ marginTop: '20px' }}>
            <h4 style={{ fontSize: '16px', fontWeight: '600' }}>4.1 引言</h4>
            <p style={{ fontSize: '14px', lineHeight: '1.6', color: '#444' }}>
              人行道场景复杂，动态障碍物与设施众多。传统的 DL-IAPS 路径规划算法虽然能生成无碰路径，但经实验发现，其优化结果往往紧贴障碍物边缘，给后续的控制与感知模块带来巨大压力，且在粗解质量不佳时容易产生危险轨迹。
              针对原算法利用“安全行驶走廊（Safe Travel Corridor）”构建几何硬约束存在求解复杂、鲁棒性差的问题，
              本章提出一种<strong>基于 ESDF（欧几里得符号距离场）的梯度优化算法</strong>。该方法摒弃了繁琐的几何走廊裁剪，
              通过构建全场距离势能，将避障约束转化为可微的代价函数，在保证安全距离的同时实现平滑轨迹生成的自动化。
            </p>

            <h4 style={{ fontSize: '16px', fontWeight: '600', marginTop: '24px' }}>4.2 算法核心原理</h4>
            
            <h5 style={{ fontSize: '15px', fontWeight: '600', marginTop: '12px' }}>4.2.1 改进的 Hybrid A* 初值搜索</h5>
            <p style={{ fontSize: '14px', lineHeight: '1.6', color: '#444' }}>
              本方案保留了 Hybrid A* 在前端搜索中的优势。它考虑车辆运动学约束（如最小转弯半径），在 3D 状态空间 {'(x, y, θ)'} 中搜索出一条无碰撞的粗糙轨迹。
              不同之处在于，该粗糙轨迹不再作为“锚点”进行硬约束，而是作为后端优化的初始猜测值（Initial Guess）。
            </p>

            <h5 style={{ fontSize: '15px', fontWeight: '600', marginTop: '12px' }}>4.2.2 ESDF 环境建模</h5>
            <p style={{ fontSize: '14px', lineHeight: '1.6', color: '#444' }}>
              为了替代原方案中的“安全行驶走廊”裁剪，我们对局部栅格地图进行<strong>欧几里得距离变换（Distance Transform）</strong>。
              对于地图中的每一个自由栅格，计算其到最近障碍物的欧式距离 {'d(x, y)'}。由此形成一个连续的梯度场，
              该场能够提供障碍物的距离信息以及推离障碍物的梯度方向 {'∇d'}，为优化提供数值依据。
            </p>

            <h4 style={{ fontSize: '16px', fontWeight: '600', marginTop: '24px' }}>4.3 基于梯度的轨迹优化设计</h4>
            
            <h5 style={{ fontSize: '15px', fontWeight: '600', marginTop: '12px' }}>4.3.1 目标函数构建</h5>
            <p style={{ fontSize: '14px', lineHeight: '1.6', color: '#444' }}>
              我们将路径规划问题建模为非线性最小二乘问题（Non-linear Least Squares），目标函数 {'J'} 由三部分组成，替代了原有的几何约束求解：
            </p>
            <div style={{ background: '#f1f8ff', padding: '12px', borderRadius: '8px', margin: '12px 0', fontFamily: 'monospace', fontSize: '12px' }}>
              J_total = w_s * J_smooth + w_r * J_ref + w_o * J_obs
            </div>
            <ul style={{ fontSize: '14px', color: '#444', paddingLeft: '20px', lineHeight: '1.6' }}>
              <li><strong>平滑代价 (J_smooth)</strong>: 最小化路径点的加速度或曲率，确保轨迹平滑，便于机器人跟踪。</li>
              <li><strong>参考路径代价 (J_ref)</strong>: 保持与全局覆盖路径或 Hybrid A* 粗解的相似性，避免优化陷入局部极小值。</li>
              <li><strong>避障势能代价 (J_obs)</strong>: 核心改进点，替代几何约束。</li>
            </ul>

            <h5 style={{ fontSize: '15px', fontWeight: '600', marginTop: '12px' }}>4.3.2 避障势能函数设计</h5>
            <p style={{ fontSize: '14px', lineHeight: '1.6', color: '#444' }}>
              原方案采用硬约束 {'L ≤ x ≤ U'}，容易造成求解器在狭窄空间无解。本方案采用<strong>软约束惩罚函数</strong>：
              设定安全阈值 {'d_safe'}（例如 0.5米）。
              当路径点与障碍物距离 {'d > d_safe'} 时，代价为 0；
              当 {'d ≤ d_safe'} 时，施加二次方惩罚：
            </p>
            <div style={{ background: '#fff0f0', padding: '10px', borderRadius: '6px', margin: '8px 0', border: '1px solid #ffcccc', fontSize: '13px', fontFamily: 'monospace' }}>
               J_obs = Σ [ k * (d_safe - d(p_i))^2 ]
            </div>
            <p style={{ fontSize: '14px', lineHeight: '1.6', color: '#444' }}>
              这种设计使得优化器能感知到障碍物的“斥力”，自动将路径推向远离障碍物的安全区域，自然形成平滑且安全的轨迹，而无需人工显式地构建和裁剪几何走廊。
            </p>

            <h4 style={{ fontSize: '16px', fontWeight: '600', marginTop: '24px' }}>4.4 算法流程总结</h4>
            <ol style={{ fontSize: '14px', color: '#444', paddingLeft: '20px', lineHeight: '1.6' }}>
              <li>输入环境栅格地图与起终点。</li>
              <li>计算全图 ESDF 场，获取距离与梯度信息。</li>
              <li>运行 Hybrid A* 获取粗糙初始路径。</li>
              <li>构建包含 ESDF 惩罚项的非线性优化问题。</li>
              <li>使用数值优化方法（如 Levenberg-Marquardt）迭代求解，输出最终路径。</li>
            </ol>
          </div>
        </div>

      </div>
    </div>
  );
};

const root = createRoot(document.getElementById('root')!);
root.render(<App />);