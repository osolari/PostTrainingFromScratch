// Offline macOS browser checks. Link the system WebKit and AppKit frameworks.
// WebView lets a command-line test render a document without opening a window.
#import <WebKit/WebKit.h>
#import <AppKit/AppKit.h>

static NSString *evaluate(WebView *view, NSString *code) {
    return [view stringByEvaluatingJavaScriptFromString:code];
}

static void drainEvents(void) {
    [[NSRunLoop currentRunLoop] runUntilDate:[NSDate dateWithTimeIntervalSinceNow:0.025]];
}

static BOOL screenshot(WebView *view, NSString *name, BOOL reader) {
    NSView *doc = view.mainFrame.frameView.documentView;
    // The gallery can run to hundreds of screens. Capture the first viewport.
    NSRect rect = doc.bounds;
    if (reader) rect.size.height = MIN(1100, rect.size.height);
    NSBitmapImageRep *pixels = [doc bitmapImageRepForCachingDisplayInRect:rect];
    [doc cacheDisplayInRect:rect toBitmapImageRep:pixels];
    NSData *png = [pixels representationUsingType:NSBitmapImageFileTypePNG properties:@{}];
    return [png writeToFile:name atomically:YES];
}

static BOOL check(NSString *file, NSString *checks, NSString *out, int width, BOOL reader) {
    NSURL *url = [NSURL fileURLWithPath:file];
    NSString *chapter = url.URLByDeletingLastPathComponent.lastPathComponent;
    NSString *name = [out stringByAppendingPathComponent:
                      [NSString stringWithFormat:@"%@-%d", chapter, width]];
    WebView *view = [[WebView alloc] initWithFrame:NSMakeRect(0, 0, width, 840)
                                        frameName:nil groupName:nil];
    // Load the exact bytes into WebKit with the document's file URL as its base.
    NSData *html = [NSData dataWithContentsOfURL:url];
    [view.mainFrame loadData:html MIMEType:@"text/html" textEncodingName:@"UTF-8" baseURL:url];
    for (int n=0; n<120; n++) {
        drainEvents();
        if (view.mainFrameTitle.length && [evaluate(view, @"document.readyState==='complete' && !!document.querySelector('main h1')") isEqual:@"true"]) break;
    }
    if (!view.mainFrameTitle.length) {
        NSLog(@"Could not open %@", file);
        [view close];
        return NO;
    }
    BOOL ok = YES;
    if (reader) for (int i=0; i<4; i++) drainEvents();
    if (width == 390 || width == 1280) {
        ok = screenshot(view, [name stringByAppendingString:@".png"], reader);
    }
    if (reader) {
        evaluate(view, @"document.getElementById('find').click()");
        for (int i=0; i<80; i++) {
            drainEvents();
            if ([evaluate(view, @"!!window.bookIndex") isEqual:@"true"]) break;
        }
    }
    NSString *result = evaluate(view,checks);
    if (![result hasPrefix:@"{"] ||
        ![result writeToFile:[name stringByAppendingString:@".json"]
                 atomically:YES encoding:NSUTF8StringEncoding error:NULL]) {
        NSLog(@"Failed to run tests on %@ at %d", file, width);
        ok = NO;
    }
    drainEvents();
    if (width == 320 || width == 768) {
        ok &= screenshot(view, [name stringByAppendingString:@"-expanded.png"], reader);
    }
    if (![evaluate(view, @"document.documentElement.dataset.passed") isEqual:@"true"]) {
        NSLog(@"See %@.json for failed checks", name);
        ok = NO;
    }
    [view close];
    return ok;
}

int main(int argc, const char *argv[]) {
    @autoreleasepool {
        if (argc < 4) {
            fprintf(stderr, "Usage: webkit OUTPUT_DIR CHECKS.js PAGE.html ...\n");
            return 2;
        }
        NSString *out = @(argv[1]);
        NSString *checks = [NSString stringWithContentsOfFile:@(argv[2])
                                      encoding:NSUTF8StringEncoding error:NULL];
        if (!checks || ![[NSFileManager defaultManager] createDirectoryAtPath:out
                         withIntermediateDirectories:YES attributes:nil error:NULL]) return 2;
        BOOL reader = [@(argv[2]).lastPathComponent isEqual:@"reader.js"];
        int failures = 0;
        int widths[] = {1280, 390, 320, 360, 768, 1024};
        for (int i=3; i<argc; i++) {
            for (int k=0; k<sizeof(widths)/sizeof(widths[0]); k++) {
                @autoreleasepool {
                    if (!check(@(argv[i]),checks,out,widths[k],reader)) failures++;
                }
            }
        }
        printf("%d documents, %zu widths, %d failed runs\n", argc - 3, sizeof(widths)/sizeof(widths[0]), failures);
        return failures ? 1 : 0;
    }
}
