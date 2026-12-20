# 368. 最大整除子集

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/368/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 把前驱按链长分桶

对升序处理的每个数，从已有最长链的末尾开始检查。找到能整除当前数的末尾便可停止，因为更短的链不可能改进答案。各桶的末尾按值递增，超过当前数一半的正整数也无需再试。最坏时间 O(n²)，前驱字典和分桶合计 O(n) 额外空间。

该 Python 3 版本已通过 2 组公开样例和 75 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def largestDivisibleSubset(self, nums):
        levels = []
        prev = {}
        for x in sorted(nums):
            for depth in range(len(levels) - 1, -1, -1):
                found = None
                for v in levels[depth]:
                    if v * 2 > x:
                        break
                    if x % v == 0:
                        found = v
                        break
                if found is not None:
                    prev[x] = found
                    dest = depth + 1
                    break
            else:
                dest = 0
            if dest == len(levels):
                levels.append([])
            levels[dest].append(x)
        out = []
        v = levels[-1][0]
        while v is not None:
            out.append(v)
            v = prev.get(v)
        return out[::-1]
```
