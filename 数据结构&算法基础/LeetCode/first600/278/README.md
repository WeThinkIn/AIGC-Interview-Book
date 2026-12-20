# 278. 第一个错误的版本

简单 · 算法 · [原题](https://leetcode.cn/problems/first-bad-version/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../277/README.md) · [下一题](../279/README.md)

版本从某一处开始全部有误，只能通过给定接口检查一个版本是否有误，求最早的错误版本。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/first-bad-version/submissions/764040268/) | 24/24 | 46 ms | 77.95% | 18.9 MB | 97.61% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 二分第一个返回真的版本

将候选区间初始化为第一版到第 n 版。检查中点，若有误则保留中点及其左侧，若无误则从下一版继续。

### 为什么成立

错误版本构成连续后缀，中点的判定足以排除半个区间。剩余区间始终包含第一个错误版本，最后只剩它。

时间复杂度为 `O(log n) 次接口调用`，辅助空间为 `O(1)`。

### 边界条件

题面示例中的错误版本仅用于初始化平台回调。解法只接收版本总数，且必须调用给定的 isBadVersion。

### Python 3

```python
class Solution:
    def firstBadVersion(self, n):
        lo, hi = 1, n
        while lo < hi:
            mid = (lo + hi) // 2
            if isBadVersion(mid):
                hi = mid
            else:
                lo = mid + 1
        return lo
```

## C++ 与 Java 的实现细节

闭区间始终包含第一个坏版本。命中坏版本保留中点，命中好版本排除中点及左侧。差值折半防止下标相加溢出，接口调用 O(log n) 次，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int firstBadVersion(int n) {
        int lo = 1, hi = n;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (isBadVersion(mid))
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
};
```

### Java

```java
class Solution extends VersionControl {
    public int firstBadVersion(int n) {
        int lo = 1, hi = n;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (isBadVersion(mid))
                hi = mid;
            else
                lo = mid + 1;
        }
        return lo;
    }
}
```

## 本地复核

Python 3 通过 2 + 82 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
