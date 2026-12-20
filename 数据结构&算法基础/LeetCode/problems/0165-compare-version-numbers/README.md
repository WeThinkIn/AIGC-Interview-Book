# 165. 比较版本号

[力扣中国站原题](https://leetcode.cn/problems/compare-version-numbers/) · 中等 · [Python 3 源码](solution.py) · [同组题目](../../catalog/0101-0200.md)

[本题判题记录](https://leetcode.cn/problems/compare-version-numbers/submissions/764038726/)已核对 91/91 个用例。运行时间 0 ms，击败 **100.00%**，内存 19.1 MB，击败 49.74%。 [查看同语言对比](../../官方判题.md)

按数字段比较两个版本号，缺少的末尾修订号视为零。

## 逐段比较修订号

用点号分段，较短的一边自动补零。转为整数后比较对应修订号，遇到不同的首段就返回。

## 为什么成立

版本的优先级从左往右递减。此前各段相等时，首个不相等的数值足以决定版本次序。

## Python 3 实现

```python
from itertools import zip_longest


class Solution:
    def compareVersion(self, version1, version2):
        for a, b in zip_longest(
            version1.split("."), version2.split("."), fillvalue="0"
        ):
            x, y = int(a), int(b)
            if x != y:
                return 1 if x > y else -1
        return 0
```

时间为 O(m+n)，辅助空间为 O(m+n)。

## 边界与验证

前导零不改变数值。直接比较字符串会误判 10 和 2 的大小。

本地通过 3 组公开输入和 100 组补充测试。中国站状态为「官方通过」。[查看验证记录](verification.json)

双指针 · 字符串

[按题号查找](../../题库索引.md) · [返回总目录](../../README.md)
