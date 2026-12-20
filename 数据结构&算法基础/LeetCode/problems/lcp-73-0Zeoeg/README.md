# LCP 73. 探险营地

[力扣中国站原题](https://leetcode.cn/problems/0Zeoeg/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/LCP.md)

给出初始已知营地和后续多次行程，返回首次发现新营地最多的行程编号。

## 用集合大小的变化计算新增营地

依次按箭头拆分行程，把每个名称加入已知集合。集合大小的增量就是本轮发现的数量。第零轮仅登记，之后只有严格超过已有纪录时才替换答案。

## 为什么成立

集合只会在加入此前不存在的名称时增大，因此同一轮重复经过的营地只计一次，之前见过的也不会再计入。L 是输入的字符总量加行程数。

## Python 3 实现

```python
class Solution:
    def adventureCamp(self, expeditions):
        seen = {""}
        best, answer = 0, -1
        for i, line in enumerate(expeditions):
            before = len(seen)
            seen.update(line.split("->"))
            count = len(seen) - before
            if i and count > best:
                best, answer = count, i
        return answer
```

时间为 期望 O(L)，辅助空间为 O(L)。

## 边界与验证

预先把空字符串放入集合，空行程就不会凭空增加一个营地。若所有增量都是零，保留 −1。

本地通过 3 组公开输入和 120 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)



[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
