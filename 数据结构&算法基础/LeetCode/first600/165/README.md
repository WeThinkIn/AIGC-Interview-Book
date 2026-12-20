# 165. 比较版本号

中等 · 算法 · [原题](https://leetcode.cn/problems/compare-version-numbers/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../164/README.md) · [下一题](../166/README.md)

按数字段比较两个版本号，缺少的末尾修订号视为零。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/compare-version-numbers/submissions/764038726/) | 91/91 | 0 ms | 100.00% | 19.1 MB | 49.74% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 逐段比较修订号

用点号分段，较短的一边自动补零。转为整数后比较对应修订号，遇到不同的首段就返回。

### 为什么成立

版本的优先级从左往右递减。此前各段相等时，首个不相等的数值足以决定版本次序。

时间复杂度为 `O(m+n)`，辅助空间为 `O(m+n)`。

### 边界条件

前导零不改变数值。直接比较字符串会误判 10 和 2 的大小。

### Python 3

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

## C++ 与 Java 的实现细节

按点分隔逐段解析整数，缺失段默认为零，前导零自然消失。找到首个不同段后立即决定大小。时间 O(m+n)，额外空间 O(1)。

### C++

```cpp
class Solution {
public:
    int compareVersion(string version1, string version2) {
        int i = 0, j = 0;
        while (i < version1.size() || j < version2.size()) {
            int a = 0, b = 0;
            while (i < version1.size() && version1[i] != '.')
                a = a * 10 + (version1[i++] - '0');
            while (j < version2.size() && version2[j] != '.')
                b = b * 10 + (version2[j++] - '0');
            if (a != b) return a > b ? 1 : -1;
            i++;
            j++;
        }
        return 0;
    }
};
```

### Java

```java
class Solution {
    public int compareVersion(String version1, String version2) {
        int i = 0, j = 0;
        while (i < version1.length() || j < version2.length()) {
            int a = 0, b = 0;
            while (i < version1.length() && version1.charAt(i) != '.')
                a = a * 10 + (version1.charAt(i++) - '0');
            while (j < version2.length() && version2.charAt(j) != '.')
                b = b * 10 + (version2.charAt(j++) - '0');
            if (a != b)
                return a > b ? 1 : -1;
            i++;
            j++;
        }
        return 0;
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
