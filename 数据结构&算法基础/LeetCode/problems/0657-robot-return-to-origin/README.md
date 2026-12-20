# 657. 机器人能否返回原点

[力扣中国站原题](https://leetcode.cn/problems/robot-return-to-origin/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0601-0700.md)

[本题判题记录](https://leetcode.cn/problems/robot-return-to-origin/submissions/764151483/)已核对 79/79 个用例。运行时间 0 ms，击败 **100.00%**，内存 19 MB，击败 82.94%。 [查看同语言对比](../../官方判题.md)

判断完成全部移动后是否回到原点。

## 分别抵消水平与竖直位移

统计四个方向的步数，比较相反方向是否相等。

## 为什么成立

每一步只改变一个坐标，且同一轴上的两个方向贡献互为相反数。两个方向的净位移都为零恰好等价于终点是原点。

## Python 3 实现

```python
class Solution:
    def judgeCircle(self, moves):
        return moves.count("U") == moves.count("D") and moves.count("L") == moves.count(
            "R"
        )
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

只需终点，两种方向可以相隔任意多步，无需相邻抵消。

本地通过 2 组公开输入和 52 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

字符串 · 模拟

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
