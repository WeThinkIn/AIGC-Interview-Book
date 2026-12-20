# 1769. 移动所有球到每个盒子所需的最小操作数

[力扣中国站原题](https://leetcode.cn/problems/minimum-number-of-operations-to-move-all-balls-to-each-box/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

一次可将一个球移动到相邻盒子，分别求将所有球移到每个盒子的最少操作数。

## 移动目标盒时只更新左右球数之差

先计算全部球到零号盒的距离和。把目标盒向右移动一格时，左侧和当前的球各多走一步，剩下的球各少走一步。

## 为什么成立

每个球独立移动时最少步数就是它离目标的距离，沿直线即可取到。故距离和的相邻差正好为左侧球数减去右侧球数。

## Python 3 实现

```python
class Solution:
    def minOperations(self, boxes):
        count = boxes.count("1")
        cost = sum(i for i, c in enumerate(boxes) if c == "1")
        ans = []
        left = 0
        for c in boxes:
            ans.append(cost)
            left += c == "1"
            cost += 2 * left - count
        return ans
```

时间为 O(n)，辅助空间为 O(1)，不计输出。

## 边界与验证

移动前要把当前盒子里的球算入左侧。没有球时各项均为零。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

数组 · 字符串 · 前缀和

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
