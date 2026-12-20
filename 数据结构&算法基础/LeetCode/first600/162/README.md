# 162. 寻找峰值

中等 · 算法 · [原题](https://leetcode.cn/problems/find-peak-element/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../161/README.md) · [下一题](../163/README.md)

相邻元素互不相同，返回任意一个严格高于两侧的峰值下标。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/find-peak-element/submissions/764038621/) | 79/79 | 0 ms | 100.00% | 18.9 MB | 99.40% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 二分保留上坡指向的一侧

比较中点和它的右邻居。若向右上升，搜索右半段，否则保留中点及左半段。

### 为什么成立

每次保留区间的左端都高于其左邻、右端都高于其右邻，数组外视为负无穷。区间最大值因此一定是峰，收缩到单点时该位置就是答案。

时间复杂度为 `O(log n)`，辅助空间为 `O(1)`。

### 边界条件

下降时中点自身可能就是峰。循环条件保证中点始终有右邻居。

### Python 3

```python
class Solution:
    def findPeakElement(self, nums):
        lo, hi = 0, len(nums) - 1
        while lo < hi:
            mid = (lo + hi) // 2
            if nums[mid] < nums[mid + 1]:
                lo = mid + 1
            else:
                hi = mid
        return lo
```

## C++ 与 Java 的实现细节

相邻值不同。若中点向右上升，则沿上坡到右侧必遇到峰值，否则中点及其左侧必有峰值。时间 O(log n)，空间 O(1)。

### C++

```cpp
class Solution {
public:
    int findPeakElement(vector<int>& nums) {
        int l = 0, r = nums.size() - 1;
        while (l < r) {
            int mid = (l + r) / 2;
            if (nums[mid] < nums[mid + 1])
                l = mid + 1;
            else
                r = mid;
        }
        return l;
    }
};
```

### Java

```java
class Solution {
    public int findPeakElement(int[] nums) {
        int l = 0, r = nums.length - 1;
        while (l < r) {
            int mid = (l + r) / 2;
            if (nums[mid] < nums[mid + 1])
                l = mid + 1;
            else
                r = mid;
        }
        return l;
    }
}
```

## 本地复核

Python 3 通过 2 + 101 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
