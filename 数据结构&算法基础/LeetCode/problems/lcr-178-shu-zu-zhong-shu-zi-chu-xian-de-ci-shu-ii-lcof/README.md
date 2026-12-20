# LCR 178. 训练计划 VI

[力扣中国站原题](https://leetcode.cn/problems/shu-zu-zhong-shu-zi-chu-xian-de-ci-shu-ii-lcof/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCR.md)

一次示范与若干组三次重复动作混在一起，找出只出现一次的示范者编号。

## 用二进制状态机消除出现三次的编号

用 once 和 twice 记录每个二进制位上出现次数模三后的余数。新数字中为一的位会推动相应计数从零到一、再到二、最后回到零。

## 为什么成立

每个学员恰好贡献三份相同的二进制位，这些贡献对三取余都为零。最终 once 中留下的置位正好是教练的编号。

## Python 3 实现

```python
class Solution:
    def trainingPlan(self, actions):
        once = twice = 0
        for x in actions:
            once = (once ^ x) & ~twice
            twice = (twice ^ x) & ~once
        return once
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

计算 twice 时应读取本轮更新后的 once。只用异或能消去偶数次重复，无法消去三次重复。

本地通过 2 组公开输入和 70 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

位运算 · 数组

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
