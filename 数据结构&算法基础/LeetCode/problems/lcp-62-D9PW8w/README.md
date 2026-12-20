# LCP 62. 交通枢纽

[力扣中国站原题](https://leetcode.cn/problems/D9PW8w/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

找出没有出发线路，且其他每个地点都有直达线路通往它的地点。

## 先找唯一无出边点，再核实所有直达边

从终点集合中移除所有起点，剩下的都是无出边地点。只保留唯一候选，并比较直达它的起点集合与全体起点集合。

## 为什么成立

若有两个无出边地点，二者都无法直达另一个，因此不可能有枢纽。唯一无出边地点存在时，其他地点都是起点，检查直达集合即可。

## Python 3 实现

```python
class Solution:
    def transportationHub(self, path):
        out = {a for a, b in path}
        sinks = {b for a, b in path} - out
        if len(sinks) != 1:
            return -1
        target = sinks.pop()
        return target if {a for a, b in path if b == target} == out else -1
```

时间为 期望 O(m)，m 为线路数，辅助空间为 O(n)，n 为地点数。

## 边界与验证

重复线路不能当成不同地点。题目要求直接相连，经过中转不满足。

本地通过 2 组公开输入和 75 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

图

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
