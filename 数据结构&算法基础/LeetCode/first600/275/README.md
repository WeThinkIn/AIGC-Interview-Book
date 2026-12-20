# 275. H 指数 II

中等 · 算法 · [原题](https://leetcode.cn/problems/h-index-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../274/README.md) · [下一题](../276/README.md)

论文引用次数已按非降序排列，求最大的 h 指数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/h-index-ii/submissions/764043569/) | 83/83 | 0 ms | 100.00% | 24.4 MB | 21.08% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 二分第一个达到后缀长度的引用数

在位置 i 检查该篇的引用数是否至少为 n−i。二分查找首个满足条件的位置，返回相应后缀长度。

### 为什么成立

向右移动时引用数不减，要求的后缀长度递减，判定具有单调性。引用数最高的 h 篇是长度为 h 的后缀，其最小值决定 h 是否可行。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

将 n 作为找不到时的哨兵下标，返回值自然为零，搜索时不会读取越界元素。

### Python 3

```python
class Solution:
    def hIndex(self, citations):
        n = len(citations)
        lo, hi = 0, n
        while lo < hi:
            mid = (lo + hi) // 2
            if citations[mid] >= n - mid:
                hi = mid
            else:
                lo = mid + 1
        return n - lo
```

## C++ 与 Java 的实现细节

引用数已升序排列，向右移动时论文引用数不减，后缀长度递减。二分第一个引用数不小于后缀长度的下标。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int hIndex(vector<int>& citations) {
        int n = citations.size(), lo = 0, hi = n;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (citations[mid] >= n - mid)
                hi = mid;
            else
                lo = mid + 1;
        }
        return n - lo;
    }
};
```

### Java

```java
class Solution {
    public int hIndex(int[] citations) {
        int n = citations.length, lo = 0, hi = n;
        while (lo < hi) {
            int mid = lo + (hi - lo) / 2;
            if (citations[mid] >= n - mid)
                hi = mid;
            else
                lo = mid + 1;
        }
        return n - lo;
    }
}
```

## 本地复核

Python 3 通过 2 + 100 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
