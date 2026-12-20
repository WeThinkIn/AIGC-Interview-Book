# 88. 合并两个有序数组

简单 · 算法 · [原题](https://leetcode.cn/problems/merge-sorted-array/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../87/README.md) · [下一题](../89/README.md)

将两个有序数组原地合并到第一个数组中，它的末尾已经预留足够位置。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/merge-sorted-array/submissions/764035842/) | 63/63 | 0 ms | 100.00% | 18.9 MB | 97.11% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 从预留空间的末尾开始合并

两个游标分别从两段有效元素的末尾开始，每次把较大的值写进当前最右侧空位。第二段用尽即可结束。

### 为什么成立

写入位置为 i+j+1。当第二段还有元素时，该下标严格大于第一段待处理末尾 i，所以不会覆盖未读数据。每次写入的是剩余元素中的最大值。

时间复杂度为 `O(m+n)`，辅助空间为 `O(1)`。

### 边界条件

第一个数组中的有效零与预留零只能通过 m 区分。m 为 0 时要把第二段全部写入。

### Python 3

```python
class Solution:
    def merge(self, nums1: list[int], m: int, nums2: list[int], n: int) -> None:
        i, j = m - 1, n - 1
        for write in range(m + n - 1, -1, -1):
            if j < 0:
                break
            if i >= 0 and nums1[i] > nums2[j]:
                nums1[write] = nums1[i]
                i -= 1
            else:
                nums1[write] = nums2[j]
                j -= 1
```

## C++ 与 Java 的实现细节

从尾部向前写入两段剩余元素中的较大值，确保不会覆盖第一段尚未读取的数。第二段耗尽时其余元素已在正确位置。时间 O(m+n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    void merge(vector<int>& nums1, int m, vector<int>& nums2, int n) {
        int pos = m + n;
        while (n > 0) {
            if (m > 0 && nums1[m - 1] > nums2[n - 1])
                nums1[--pos] = nums1[--m];
            else
                nums1[--pos] = nums2[--n];
        }
    }
};
```

### Java

```java
class Solution {
    public void merge(int[] nums1, int m, int[] nums2, int n) {
        int pos = m + n;
        while (n > 0) {
            if (m > 0 && nums1[m - 1] > nums2[n - 1])
                nums1[--pos] = nums1[--m];
            else
                nums1[--pos] = nums2[--n];
        }
    }
}
```

## 本地复核

Python 3 通过 3 + 100 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
