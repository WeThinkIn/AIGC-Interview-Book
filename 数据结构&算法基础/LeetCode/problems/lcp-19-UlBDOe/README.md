# LCP 19. 秋叶收藏集

[力扣中国站原题](https://leetcode.cn/problems/UlBDOe/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

将叶片串改为三段非空的红、黄、红序列，求最少替换次数。

## 按红黄红三个阶段更新最少替换数

三个状态分别表示当前前缀已进入第一段、第二段和第三段时的最小代价。每步只允许停留在原段或从上一段转入，并补上本字符不合颜色的代价。

## 为什么成立

合法划分的段号只能单调增加且不能跨段。每个状态取两种合法来源的最小值，就能覆盖所有满足非空约束的前缀划分。

## Python 3 实现

```python
class Solution:
    def minimumOperations(self, leaves):
        red = int(leaves[0] == "y")
        yellow = last = len(leaves) + 1
        for i in range(1, len(leaves)):
            c = leaves[i]
            last = min(last, yellow) + (c == "y")
            yellow = min(yellow, red) + (c == "r")
            red += c == "y"
        return last
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

首字符只能属于第一段，后两段初值设为不可达。倒序更新确保同一个字符不会同时占两段。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 动态规划

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
