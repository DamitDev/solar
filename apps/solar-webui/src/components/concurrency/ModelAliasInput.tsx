import { useCallback, useId, useLayoutEffect, useMemo, useRef, useState, type KeyboardEvent } from 'react';
import { createPortal } from 'react-dom';
import { ChevronDown } from 'lucide-react';

interface ModelAliasInputProps {
  value: string;
  onChange: (value: string) => void;
  suggestions: string[];
  placeholder?: string;
  ariaLabel: string;
}

interface DropdownPosition {
  left: number;
  width: number;
  top?: number;
  bottom?: number;
  maxHeight: number;
  openUp: boolean;
}

const OPTION_HEIGHT = 32;
const MAX_VISIBLE_OPTIONS = 6;
const DROPDOWN_BORDER_HEIGHT = 2;
const MAX_DROPDOWN_HEIGHT = MAX_VISIBLE_OPTIONS * OPTION_HEIGHT + DROPDOWN_BORDER_HEIGHT;
const DROPDOWN_SHADOW_DOWN = '0 8px 12px -8px rgba(0, 0, 0, 0.35), 0 2px 4px -4px rgba(0, 0, 0, 0.2)';
const DROPDOWN_SHADOW_UP = '0 -8px 12px -8px rgba(0, 0, 0, 0.35), 0 -2px 4px -4px rgba(0, 0, 0, 0.2)';

export function ModelAliasInput({ value, onChange, suggestions, placeholder, ariaLabel }: ModelAliasInputProps) {
  const [open, setOpen] = useState(false);
  const [activeIndex, setActiveIndex] = useState(-1);
  const [position, setPosition] = useState<DropdownPosition | null>(null);
  const inputRef = useRef<HTMLInputElement>(null);
  const dropdownRef = useRef<HTMLDivElement>(null);
  const listboxId = useId();
  const options = useMemo(() => Array.from(new Set(suggestions)).sort((a, b) => a.localeCompare(b)), [suggestions]);
  const showOptions = open && options.length > 0;
  const highlightedIndex = activeIndex >= 0 && activeIndex < options.length ? activeIndex : -1;
  const optionId = (index: number) => `${listboxId}-option-${index}`;

  const handleKeyDown = (e: KeyboardEvent<HTMLInputElement>) => {
    const lastIndex = options.length - 1;
    if (e.key === 'Escape') {
      if (open) {
        e.preventDefault();
        setOpen(false);
        setActiveIndex(-1);
      }
      return;
    }
    if (e.key === 'ArrowDown') {
      if (options.length === 0) return;
      e.preventDefault();
      if (!open) {
        setOpen(true);
        setActiveIndex(0);
      } else if (highlightedIndex < 0 || highlightedIndex >= lastIndex) {
        setActiveIndex(0);
      } else {
        setActiveIndex(highlightedIndex + 1);
      }
      return;
    }
    if (e.key === 'ArrowUp') {
      if (options.length === 0) return;
      e.preventDefault();
      if (!open) {
        setOpen(true);
        setActiveIndex(lastIndex);
      } else if (highlightedIndex <= 0) {
        setActiveIndex(lastIndex);
      } else {
        setActiveIndex(highlightedIndex - 1);
      }
      return;
    }
    if (e.key === 'Home' && open) {
      if (options.length === 0) return;
      e.preventDefault();
      setActiveIndex(0);
      return;
    }
    if (e.key === 'End' && open) {
      if (options.length === 0) return;
      e.preventDefault();
      setActiveIndex(lastIndex);
      return;
    }
    if (e.key === 'Enter' && open && highlightedIndex >= 0) {
      const option = options[highlightedIndex];
      if (option !== undefined) {
        e.preventDefault();
        onChange(option);
        setOpen(false);
        setActiveIndex(-1);
      }
    }
  };

  const closeOptions = () => {
    setOpen(false);
    setActiveIndex(-1);
  };

  const updatePosition = useCallback(() => {
    const input = inputRef.current;
    if (!input) return;
    const rect = input.getBoundingClientRect();
    const gap = 4;
    const viewportPadding = 8;
    const contentHeight = options.length * OPTION_HEIGHT + DROPDOWN_BORDER_HEIGHT;
    const desiredHeight = Math.min(contentHeight, MAX_DROPDOWN_HEIGHT);

    const viewport = { top: 0, bottom: window.innerHeight, left: 0, right: window.innerWidth };
    let boundary = viewport;
    let ancestor = input.parentElement;
    while (ancestor && ancestor !== document.body) {
      const style = window.getComputedStyle(ancestor);
      if (/(auto|scroll)/.test(style.overflowY) || /(auto|scroll)/.test(style.overflow)) {
        const ancestorRect = ancestor.getBoundingClientRect();
        boundary = {
          top: Math.max(viewport.top, ancestorRect.top),
          bottom: Math.min(viewport.bottom, ancestorRect.bottom),
          left: Math.max(viewport.left, ancestorRect.left),
          right: Math.min(viewport.right, ancestorRect.right),
        };
        break;
      }
      ancestor = ancestor.parentElement;
    }

    const spaceBelow = Math.max(0, boundary.bottom - rect.bottom - gap - viewportPadding);
    const spaceAbove = Math.max(0, rect.top - boundary.top - gap - viewportPadding);
    const openUp = spaceBelow < desiredHeight && spaceAbove > spaceBelow;
    const maxHeight = Math.min(desiredHeight, openUp ? spaceAbove : spaceBelow);
    const width = Math.min(rect.width, Math.max(0, boundary.right - boundary.left - viewportPadding * 2));
    const left = Math.max(
      boundary.left + viewportPadding,
      Math.min(rect.left, boundary.right - viewportPadding - width),
    );
    setPosition({
      left,
      width,
      top: openUp ? undefined : rect.bottom + gap,
      bottom: openUp ? window.innerHeight - rect.top + gap : undefined,
      maxHeight,
      openUp,
    });
  }, [options.length]);

  useLayoutEffect(() => {
    if (!showOptions) {
      setPosition(null);
      return;
    }
    updatePosition();
    const closeOnResize = () => setOpen(false);
    const closeOnScroll = (event: Event) => {
      if (event.target instanceof Node && dropdownRef.current?.contains(event.target)) return;
      setOpen(false);
    };
    window.addEventListener('resize', closeOnResize);
    window.addEventListener('scroll', closeOnScroll, true);
    return () => {
      window.removeEventListener('resize', closeOnResize);
      window.removeEventListener('scroll', closeOnScroll, true);
    };
  }, [showOptions, updatePosition]);

  return (
    <div className="relative min-w-0 flex-1">
      <input
        ref={inputRef}
        type="text"
        role="combobox"
        aria-label={ariaLabel}
        aria-autocomplete="list"
        aria-expanded={showOptions}
        aria-controls={showOptions ? listboxId : undefined}
        aria-activedescendant={showOptions && highlightedIndex >= 0 ? optionId(highlightedIndex) : undefined}
        aria-haspopup="listbox"
        value={value}
        onChange={(e) => {
          onChange(e.target.value);
          setOpen(true);
          setActiveIndex(-1);
        }}
        onFocus={() => setOpen(true)}
        onClick={() => setOpen(true)}
        onBlur={(e) => {
          if (e.relatedTarget instanceof Node && dropdownRef.current?.contains(e.relatedTarget)) return;
          closeOptions();
        }}
        onKeyDown={handleKeyDown}
        placeholder={placeholder}
        autoComplete="off"
        className="w-full px-3 py-2 pr-8 bg-nord-2 border border-nord-3 text-nord-6 placeholder-nord-4 placeholder:opacity-60 rounded-md focus:outline-none focus:ring-2 focus:ring-nord-10"
      />
      <ChevronDown
        size={14}
        aria-hidden="true"
        className="pointer-events-none absolute right-2.5 top-1/2 -translate-y-1/2 text-nord-4"
      />
      {showOptions &&
        position &&
        createPortal(
          <div
            ref={dropdownRef}
            id={listboxId}
            role="listbox"
            aria-label={ariaLabel}
            style={{
              position: 'fixed',
              left: position.left,
              width: position.width,
              top: position.top,
              bottom: position.bottom,
              maxHeight: position.maxHeight,
              boxSizing: 'border-box',
              boxShadow: position.openUp ? DROPDOWN_SHADOW_UP : DROPDOWN_SHADOW_DOWN,
              zIndex: 60,
            }}
            className="overflow-y-auto overscroll-contain rounded-md border border-nord-3 bg-nord-2"
          >
            {options.map((option, index) => {
              const highlighted = index === highlightedIndex;
              return (
                <button
                  key={option}
                  id={optionId(index)}
                  type="button"
                  role="option"
                  tabIndex={-1}
                  aria-selected={option === value}
                  onMouseDown={(e) => e.preventDefault()}
                  onMouseEnter={() => setActiveIndex(index)}
                  onClick={() => {
                    onChange(option);
                    closeOptions();
                  }}
                  className={`flex h-8 w-full items-center px-3 text-left text-sm text-nord-6 hover:bg-nord-3 focus:bg-nord-3 focus:outline-none ${
                    highlighted || option === value ? 'bg-nord-3' : ''
                  }`}
                >
                  {option}
                </button>
              );
            })}
          </div>,
          document.body,
        )}
    </div>
  );
}
