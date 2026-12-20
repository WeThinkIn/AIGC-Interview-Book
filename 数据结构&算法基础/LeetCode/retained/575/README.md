# 575. 分糖果

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/575/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 达到可选的种类上限就停止

每遇到一种新糖果就把它加入集合。若已经收集到总数一半的不同种类，剩余输入无论是什么都不可能再提高答案。期望时间最坏扫描 O(n) 个元素，辅助空间 O(min(d,n/2))，其中 d 是实际种类数。

该 Python 3 版本已通过 3 组公开样例和 50 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def distributeCandies(self, candyType):
        limit = len(candyType) // 2
        seen = set()
        for x in candyType:
            seen.add(x)
            if len(seen) == limit:
                return limit
        return len(seen)
```
