# 1704. 判断字符串的两半是否相似

[力扣中国站原题](https://leetcode.cn/problems/determine-if-string-halves-are-alike/) · 简单 · [Python 3 源码](solution.py) · [同组题目](../../catalog/1701-1800.md)

判断偶长字符串的前后两半包含的元音数量是否相同。

## 同步比较两半的元音贡献

同时读取两个半串对应位置，前半的元音贡献一，后半贡献负一，最后比较总和与零。

## 为什么成立

逐位相加的差恰好等于两半元音总数之差，零差值等价于数量相同。

## Python 3 实现

```python
class Solution:
    def halvesAreAlike(self, s):
        vowels = set("aeiouAEIOU")
        m = len(s) // 2
        return sum((s[i] in vowels) - (s[i + m] in vowels) for i in range(m)) == 0
```

时间为 O(n)，辅助空间为 O(1)。

## 边界与验证

大写和小写元音都需识别。相同位置不要求是相同字母。

本地通过 2 组公开输入和 80 组补充测试。中国站状态为「尚未提交」。[查看验证记录](verification.json)

字符串 · 计数

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
