# 321. 拼接最大数

困难 · 算法 · [原题](https://leetcode.cn/problems/create-maximum-number/) · [全部题号](../README.md) · [验证记录](verification.json) · [上一题](../320/README.md) · [下一题](../322/README.md)

在两个数字数组中选取共 k 位并穿插合并，保持各自顺序，使结果最大。

<div align="center">

| 源码 | 中国站 | 用例 | 耗时 | 时间击败 | 内存 | 内存击败 |
| --- | --- | --- | --- | --- | --- | --- |
| [Python 3](main.py) | [官网通过](https://leetcode.cn/problems/create-maximum-number/submissions/764044535/) | 102/102 | 73 ms | 98.60% | 19.4 MB | 38.46% |
| [C++](solution.cpp) | 本地通过 | — | — | — | — | — |
| [Java](Solution.java) | 本地通过 | — | — | — | — | — |

</div>

## 枚举两边取数个数，再比较剩余后缀

枚举第一个数组贡献的位数。各自用允许删除的次数控制单调栈，求固定长度的最大子序列。合并时从剩余字典序较大的一方取头部。

### 为什么成立

固定两边的贡献数时，将一侧替换成更大的子序列不会使合并结果变小。若首位相同，比较后缀能确定哪边应更早暴露较大的后续数字。枚举拆分便覆盖全部方案。

时间复杂度为 `O(t(m+n+k²))，t 为可行拆分数`，辅助空间为 `O(m+n)`。

### 边界条件

相同首位时不能固定选某一边。这里直接比较列表并删除首项，合并最坏会花二次时间。

### Python 3

```python
class Solution:
    def maxNumber(self, nums1, nums2, k):
        def take(nums, size):
            drop = len(nums) - size
            stack = []
            for x in nums:
                while drop and stack and stack[-1] < x:
                    stack.pop()
                    drop -= 1
                stack.append(x)
            return stack[:size]

        best = []
        for i in range(max(0, k - len(nums2)), min(k, len(nums1)) + 1):
            left = take(nums1, i)
            right = take(nums2, k - i)
            result = []
            while left and right:
                pick = left if left > right else right
                result.append(pick.pop(0))
            result.extend(left or right)
            if result > best:
                best = result
        return best
```

## C++ 与 Java 的实现细节

枚举两组各取多少位。每组用单调栈保留固定长度的字典序最大子序列，合并遇到相同首位时比较完整剩余后缀。每次划分最坏 O(m+n+k²)，最多 k+1 种划分，额外空间 O(k)。

### C++

```cpp
class Solution {
public:
    vector<int> maxNumber(vector<int>& nums1, vector<int>& nums2, int k) {
        auto pick = [](const vector<int>& a, int count) {
            vector<int> out;
            int discard = a.size() - count;
            for (int x : a) {
                while (discard && !out.empty() && out.back() < x) {
                    out.pop_back();
                    --discard;
                }
                if (out.size() < count)
                    out.push_back(x);
                else
                    --discard;
            }
            return out;
        };
        vector<int> ans;
        for (int c = max(0, k - (int)nums2.size()); c <= min(k, (int)nums1.size()); c++) {
            auto a = pick(nums1, c), b = pick(nums2, k - c);
            auto i = a.begin(), j = b.begin();
            vector<int> res;
            res.reserve(k);
            while (i != a.end() || j != b.end()) {
                if (lexicographical_compare(i, a.end(), j, b.end()))
                    res.push_back(*j++);
                else
                    res.push_back(*i++);
            }
            if (res > ans) ans = move(res);
        }
        return ans;
    }
};
```

### Java

```java
class Solution {
    private int[] pick(int[] a, int count) {
        int[] out = new int[count];
        int discard = a.length - count, len = 0;
        for (int x : a) {
            while (discard > 0 && len > 0 && out[len - 1] < x) {
                --len;
                --discard;
            }
            if (len < count)
                out[len++] = x;
            else
                --discard;
        }
        return out;
    }
    private boolean larger(int[] a, int i, int[] b, int j) {
        while (i < a.length && j < b.length && a[i] == b[j]) {
            i++;
            j++;
        }
        return j == b.length || (i < a.length && a[i] > b[j]);
    }
    public int[] maxNumber(int[] nums1, int[] nums2, int k) {
        int[] ans = new int[k];
        for (int c = Math.max(0, k - nums2.length); c <= Math.min(k, nums1.length); c++) {
            int[] a = pick(nums1, c), b = pick(nums2, k - c), res = new int[k];
            int i = 0, j = 0;
            for (int p = 0; p < k; p++)
                res[p] = larger(a, i, b, j) ? a[i++] : b[j++];
            if (larger(res, 0, ans, 0)) ans = res;
        }
        return ans;
    }
}
```

## 本地复核

Python 3 通过 3 + 75 组、C++ 通过 3 + 9 组、Java 通过 3 + 9 组。

组数按公开样例和补充用例分别列出。官网成绩与本地测试独立统计，点击官网通过记录可打开对应提交，查看详情可能需要提交账号登录。

[复现方法](../复现.md) · [本题证据](verification.json)
