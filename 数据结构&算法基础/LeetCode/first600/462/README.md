# 462. 最小操作次数使数组元素相等 II

中等 · 算法 · [原题](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements-ii/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../461/README.md) · [下一题](../463/README.md)

每次将一个整数增一或减一，求使数组相等的最少操作数。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/minimum-moves-to-equal-array-elements-ii/submissions/764050789/) | 33/33 | 2 ms | 87.17% | 20.1 MB | 81.72% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 取中位数最小化绝对偏差和

排序后取中间位置的数作为公共目标，累加所有元素与它的绝对差。

### 为什么成立

将最小与最大、次小与次大依次配对。每对到目标的距离和至少是两数之差，目标落在两者之间即可达到。中位数同时处在所有配对区间内。

时间复杂度为 `O(n log n)`，辅助空间为 `O(n)，用于排序`。

### 边界条件

偶数长度时两个中间值之间的任一整数都最优。排序会改写输入数组。

### Python 3

```python
class Solution:
    def minMoves2(self, nums):
        nums.sort()
        mid = nums[len(nums) // 2]
        return sum(abs(x - mid) for x in nums)
```

## C++ 与 Java 的实现细节

中位数使绝对偏差总和最小。C++ 用部分选择，Java 用随机枢轴三路划分，以尽快越过大量重复值。原数组会重排，期望时间 O(n)，划分使用常数额外工作空间。

### C++

```cpp
class Solution {
public:
    int minMoves2(vector<int>& nums) {
        auto mid = nums.begin() + nums.size() / 2;
        nth_element(nums.begin(), mid, nums.end());
        long long ans = 0;
        for (int x : nums)
            ans += abs((long long)x - *mid);
        return (int)ans;
    }
};
```

### Java

```java
class Solution {
    private void swap(int[] a, int i, int j) {
        int x = a[i];
        a[i] = a[j];
        a[j] = x;
    }
    private int median(int[] a) {
        int l = 0, r = a.length - 1, target = a.length / 2;
        while (l < r) {
            int pivot = a[java.util.concurrent.ThreadLocalRandom.current().nextInt(l, r + 1)];
            int i = l, left = l, right = r;
            while (i <= right) {
                if (a[i] < pivot)
                    swap(a, left++, i++);
                else if (a[i] > pivot)
                    swap(a, i, right--);
                else
                    i++;
            }
            if (target < left)
                r = left - 1;
            else if (target > right)
                l = right + 1;
            else
                return pivot;
        }
        return a[l];
    }
    public int minMoves2(int[] nums) {
        int mid = median(nums);
        long ans = 0;
        for (int x : nums)
            ans += Math.abs((long) x - mid);
        return (int) ans;
    }
}
```

## 本地复核

Python 3 通过 2 + 65 组、C++ 通过 2 + 9 组、Java 通过 2 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
