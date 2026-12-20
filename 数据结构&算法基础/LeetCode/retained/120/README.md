# 120. 三角形最小路径和

[返回保留目录](../README.md) · [原有版本与官网成绩](../../first600/120/README.md) · [源码](variant.py) · [本地记录](verification.json)

## 用独立的滚动行保留输入

把最底一行复制到工作数组，从下往上合并。处理上层第 j 项时，下层的 j 和 j+1 都还没被覆盖，因此从左到右更新安全。时间 O(n²)，空间 O(n)，不会修改原三角形。

该 Python 3 版本已通过 2 组公开样例和 85 组补充测试。它在本次题单缩小前完成，未提交官网，不参与官网成绩排序。

```python
class Solution:
    def minimumTotal(self, triangle):
        dp = triangle[-1].copy()
        for i in range(len(triangle) - 2, -1, -1):
            for j, x in enumerate(triangle[i]):
                a, b = dp[j], dp[j + 1]
                dp[j] = x + (a if a < b else b)
        return dp[0]
```
